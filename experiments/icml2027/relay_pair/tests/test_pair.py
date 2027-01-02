"""Generated score matrices only, with independent bootstrap weights."""

import json
import unittest
from itertools import product

import numpy as np

from relay_pair import render, summarize


ARMS = ("plain", "confidence", "follow", "credit")
REFS = ("contextual", "context_alternative", "calibrated")
DOMAINS = ("English", "Chinese", "math", "QA")


def fixture():
    rng = np.random.default_rng(2561)
    panels, references = {}, {}
    for name in ARMS:
        x = np.empty((64, 8))
        x[:, :3] = rng.uniform(2, 4, size=(64, 3))
        x[:, 3] = rng.random(64)
        x[:, 4:] = rng.integers(0, 257, size=(64, 4)) / 256
        panels[name] = x
    for name in REFS:
        x = np.empty((64, 2))
        x[:, 0] = rng.uniform(2., 4., size=64)
        x[:, 1] = rng.integers(0, 257, size=64) / 256
        references[name] = x
    return panels, references


def frequency_draws(docs):
    """Build stratified frequency vectors in blocks, shared by both metrics."""
    rng = np.random.Generator(np.random.PCG64(177313))
    result = np.empty((20000, 24))
    for j in range(0, 20000, 400):
        draws = rng.integers(16, size=(400, 4, 16))
        cells = 64 * np.arange(400)[:, None, None] + np.arange(4)[None, :, None] + 4 * draws
        weights = np.bincount(cells.ravel(), minlength=400*64).reshape(400, 64)
        result[j:j+400] = (weights / 64) @ docs
    return result


class RelayPair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = fixture()
        cls.s = summarize(2048, *cls.inputs)

    def test_all_pairs_against_independent_draws(self):
        s = self.s
        self.assertEqual((s["documents"], s["targets"], s["draws"], s["seed"]),
                         (64, 16384, 20000, 177313))
        order = list(product(ARMS, REFS))
        self.assertEqual([(p["arm"], p["reference"]) for p in s["pairs"]], order)
        x, y = self.inputs
        loss = [y[r][:, 0] - x[a][:, 2] for a, r in order]
        acc = [100 * (x[a][:, 7] - y[r][:, 1]) for a, r in order]
        docs = np.column_stack(loss + acc)
        boot = frequency_draws(docs)
        for name, columns in (("loss", slice(0, 12)), ("accuracy_pp", slice(12, 24))):
            raw, draws = docs[:, columns], boot[:, columns]
            avg = raw.mean(axis=0)
            sd = draws.std(axis=0, ddof=1)
            q = np.percentile(np.max(np.abs(draws-avg) / sd, axis=1), 95)
            family = s["families"][name]
            self.assertEqual(family["size"], 12)
            self.assertAlmostEqual(q, family["critical"], places=11)
            pointwise = np.percentile(draws, [2.5, 97.5], axis=0)
            for j, p in enumerate(s["pairs"]):
                r = p[name]
                self.assertAlmostEqual(r["mean"], avg[j])
                self.assertAlmostEqual(r["sd"], sd[j])
                self.assertAlmostEqual(r["mean"], np.mean(list(r["domains"].values())))
                expected = avg[j] + np.array([-1, 1]) * q * sd[j]
                np.testing.assert_allclose(r["pointwise"], pointwise[:, j], atol=1e-12, rtol=0)
                np.testing.assert_allclose(r["simultaneous"], expected, atol=1e-12, rtol=0)
                self.assertEqual(r["simultaneous_includes_zero"], expected[0] <= 0 <= expected[1])
                self.assertEqual(sum(r["signs"].values()), 64)
                for i, d in enumerate(DOMAINS):
                    v = raw[i::4, j]
                    self.assertAlmostEqual(r["domains"][d], v.mean())
                    self.assertEqual(r["domain_signs"][d], dict(
                        positive=int((v > 0).sum()), zero=int((v == 0).sum()), negative=int((v < 0).sum())))

    def test_only_final_columns_and_correct_signs(self):
        x, y = fixture()
        for v in x.values():
            v[:, 2] = 2.
            v[:, 7] = .5
        for v in y.values():
            v[:, 0] = np.tile([2.25, 1.5, 2., 2.5], 16)
            v[:, 1] = np.tile([.25, .75, .5, .75], 16)
        s = summarize(np.int64(25344), x, y)
        self.assertIsNone(s["families"]["loss"]["critical"])
        self.assertIsNone(s["families"]["accuracy_pp"]["critical"])
        for p in s["pairs"]:
            self.assertEqual(p["loss"]["mean"], .0625)
            self.assertEqual(p["loss"]["signs"], dict(positive=32, zero=16, negative=16))
            self.assertEqual(p["accuracy_pp"]["mean"], -6.25)
            self.assertEqual(p["accuracy_pp"]["signs"], dict(positive=16, zero=16, negative=32))
            self.assertTrue(p["accuracy_pp"]["descriptive"])
        self.assertEqual(s["readers"]["plain"]["hits"], 8192)
        self.assertEqual(s["readers"]["contextual"]["domains"]["Chinese"]["hits"], 3072)
        self.assertIn("Fixed, descriptive", render(s))

    def test_early_endpoint_and_fallback(self):
        self.assertEqual(self.s["step"], 2048)
        fallback = summarize(2304, *self.inputs)
        self.assertEqual(fallback["pairs"], self.s["pairs"])
        self.assertIn("fallback checkpoint", render(fallback))
        for bad in (0, 1792, 2049, 25345, 25600, 2048., True, "2048"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                summarize(bad, *self.inputs)

    def test_reject_invalid_panels_and_references(self):
        x, y = self.inputs
        for key, value in (("credit", x["credit"].astype(np.float32)),
                           ("plain", x["plain"][:63]), ("plain", np.ma.masked_array(x["plain"])),
                           ("extra", x["plain"])):
            with self.assertRaises(ValueError):
                summarize(2048, {**x, key: value}, y)
        for col, value in ((0, -.1), (1, np.nan), (2, np.inf), (3, 1.001), (4, .1),
                           (5, .1), (6, .1), (7, .1)):
            wrong = x["follow"].copy()
            wrong[0, col] = value
            with self.assertRaises(ValueError):
                summarize(2048, {**x, "follow": wrong}, y)
        for col, value in ((0, -.1), (0, np.nan), (1, .1), (1, 1.01)):
            wrong = y["contextual"].copy()
            wrong[0, col] = value
            with self.assertRaises(ValueError):
                summarize(2048, x, {**y, "contextual": wrong})
        for bad in ({"contextual": y["contextual"]}, {**y, "contextual": x["plain"]},
                    {**y, "calibrated": y["calibrated"].astype(np.float32)}):
            with self.assertRaises(ValueError):
                summarize(2048, x, bad)

    def test_aggregate_markdown_and_json(self):
        summary = json.loads(json.dumps(self.s, sort_keys=True, allow_nan=False))
        md = render(summary)
        self.assertEqual(md, render(self.s))
        for arm, ref in product(ARMS, REFS):
            self.assertEqual(md.count(f"| {arm} | {ref} |"), 4)
        self.assertNotIn("checks", summary)
        self.assertNotIn("wins", json.dumps(summary))
        self.assertNotIn("regressions", json.dumps(summary))
        for term in ("20,000", "177313", "reference minus trained", "trained minus reference",
                     "tie rules", "compute costs"):
            self.assertIn(term, md)

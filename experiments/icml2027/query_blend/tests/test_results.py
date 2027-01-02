"""Generated histories only. Recompute family statistics with resampling frequencies."""

from copy import deepcopy
import json
import unittest

import numpy as np

from query_blend import PATHS, VIEWS, render, summarize, validate
from query_blend.report import decisions

CF, CI = "mix.credit.final", "mix.credit.initial"
PF, PI = "mix.plain.final", "mix.plain.initial"
SHAPE = (64, 256)


def fixture():
    rng = np.random.default_rng(411)
    losses = {}
    # Contextual and Credit make complementary predictions on alternating targets.
    for mode in ("single", "intact"):
        for i, path in enumerate(("contextual", "credit.final", "credit.initial",
                                  "plain.final", "plain.initial")):
            delta = (0., 0., .3, .25, .4)[i] - (.04 if mode == "intact" else 0.)
            parity = (np.arange(256) % 2 == (i == 0))
            losses[mode, path] = 3. + delta + 2 * parity + rng.uniform(-.002, .002, (64, 1))
            if i:
                losses[mode, "mix." + path] = -np.logaddexp(
                    np.log(.75) - losses[mode, "contextual"], np.log(.25) - losses[mode, path])
    hits = {k: rng.random(SHAPE) < .25 + i * .02 for i, k in enumerate(VIEWS)}
    return losses, hits


def contrasts(data, sign):
    d = {k: v.mean(axis=1) for k, v in data.items()}
    s = {k: d["single", k] for k in PATHS}
    c = [s[k] - d["intact", k] for k in ("contextual", CF, CI, PF, PI)]
    return sign * np.column_stack([
        *c, c[1] - c[0], c[1] - c[3], s["contextual"] - s[CF], s[PF] - s[CF],
        s[CI] - s[CF], s["credit.final"] - s[CF], s[PI] - s[PF],
    ])


def reference(docs):
    # One row of counts per draw. Work in small batches instead of keeping
    # the full array of sampled documents or per-target draws.
    draws = np.empty((20000, 12))
    rng = np.random.default_rng(177313)
    for start in range(0, len(draws), 400):
        ids = rng.integers(16, size=(400, 4, 16))
        weights = np.empty((400, 64))
        for slot in range(16):
            weights[:, slot * 4:slot * 4 + 4] = np.count_nonzero(ids == slot, axis=2)
        draws[start:start + 400] = (weights @ docs) / 64.
    center = docs.mean(axis=0)
    sd = draws.std(axis=0, ddof=1)
    limits = np.percentile(draws, (2.5, 97.5), axis=0)
    max_stat = np.abs((draws - center) / sd).max(axis=1)
    return center, sd, limits, np.percentile(max_stat, 95)


class TestResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.h = fixture()
        cls.result = summarize(cls.x, cls.h)

    def test_two_simultaneous_families(self):
        for metric, data, sign in (("loss", self.x, 1.), ("hit", self.h, -1.)):
            docs = contrasts(data, sign)
            center, sd, limits, critical = reference(docs)
            block = self.result[metric]
            self.assertEqual(len(block["effects"]), 12)
            self.assertAlmostEqual(block["critical"], critical, places=9)
            for i, row in enumerate(block["effects"]):
                self.assertFalse(row["descriptive"])
                self.assertAlmostEqual(row["mean"], center[i], places=12)
                self.assertAlmostEqual(row["sd"], sd[i], places=12)
                expected = center[i] + np.array([-1., 1.]) * sd[i] * critical
                np.testing.assert_allclose(row["simultaneous"], expected, atol=2e-12, rtol=0.)
                np.testing.assert_allclose(row["pointwise"], limits[:, i], atol=2e-12, rtol=0.)
                for j, name in enumerate(("English", "Chinese", "math", "QA")):
                    self.assertAlmostEqual(row["domains"][name], docs[j::4, i].mean(), places=12)
                self.assertEqual(row["wins"], np.count_nonzero(docs[:, i] > 0.))
                self.assertEqual(row["ties"], np.count_nonzero(docs[:, i] == 0.))
                self.assertEqual(row["losses"], np.count_nonzero(docs[:, i] < 0.))
        self.assertEqual(self.result["checks"], dict(useful_second_query=True, single_within_001=False,
                         meaningful_blend=True, credit_specific=True, useful_external_second_read=True))

    def test_levels_hits_and_report(self):
        for row in self.result["levels"]:
            key = row["mode"], row["path"]
            self.assertAlmostEqual(row["loss"]["mean"], self.x[key].mean())
            self.assertEqual(row["hit"]["mean"], self.h[key].mean())
            self.assertEqual(row["correct"], self.h[key].sum())
        rows = self.result["hit"]["effects"]
        for i in (5, 6):
            self.assertIsNone(rows[i]["fixed"])
            self.assertIsNone(rows[i]["broken"])
        for i, before, after in [(1, ("single", CF), ("intact", CF)),
                                 (10, ("single", "credit.final"), ("single", CF)),
                                 (11, ("single", PI), ("single", PF))]:
            left, right = self.h[before], self.h[after]
            self.assertEqual(rows[i]["fixed"], np.count_nonzero(~left & right))
            self.assertEqual(rows[i]["broken"], np.count_nonzero(left & ~right))
        text = render(self.result)
        self.assertEqual(text, render(json.loads(json.dumps(self.result, allow_nan=False))))
        self.assertEqual(text.count("12. Single mix.plain.initial"), 2)
        self.assertIn("| Single-query blend over both components | 8 and 11 | Yes |", text)
        self.assertIn("Gain in hit fraction", text)

    def test_constant_strata_cannot_pass(self):
        # Document gains are nonzero and differ by domain but are fixed within each.
        row = np.arange(64)[:, None] % 4
        x = {k: np.full(SHAPE, 3.) for k in VIEWS}
        x["intact", CF] -= .125 + .0625 * row
        h = {k: np.zeros(SHAPE, dtype=bool) for k in VIEWS}
        r = summarize(x, h)
        for metric in ("loss", "hit"):
            self.assertIsNone(r[metric]["critical"])
            self.assertTrue(all(a["descriptive"] for a in r[metric]["effects"]))
        self.assertFalse(any(r["checks"].values()))
        self.assertIn("All contrasts are constant", render(r))
        x["intact", CF] = x["single", CF]
        self.assertFalse(summarize(x, h)["checks"]["single_within_001"])

    def test_decision_boundaries(self):
        def test_row(mean=.01, lower=.001, upper=.02, descriptive=False):
            return dict(mean=mean, simultaneous=[lower, upper], descriptive=descriptive)
        rows = [test_row() for _ in range(12)]
        self.assertTrue(decisions(rows)["useful_second_query"])
        self.assertTrue(decisions(rows)["meaningful_blend"])
        rows[1] = test_row(0., -.001, .001)
        self.assertFalse(decisions(rows)["single_within_001"])
        rows[1]["simultaneous"][1] = .0009999
        self.assertTrue(decisions(rows)["single_within_001"])
        for idx, key in ((1, "useful_second_query"), (7, "meaningful_blend"),
                         (10, "meaningful_blend"), (8, "credit_specific"),
                         (9, "useful_external_second_read")):
            for bad in (test_row(.009999), test_row(lower=0.), test_row(descriptive=True)):
                rows[idx] = bad
                self.assertFalse(decisions(rows)[key])
            rows[idx] = test_row()

    def test_input_contract(self):
        k = VIEWS[0]
        invalid = [np.zeros(SHAPE, np.float32), np.zeros((256, 64)),
                   np.full(SHAPE, np.nan), np.full(SHAPE, -1.)]
        for bad in invalid:
            with self.assertRaises(ValueError):
                summarize({**self.x, k: bad}, self.h)
        with self.assertRaises(ValueError):
            summarize(self.x, {**self.h, k: np.zeros(SHAPE, np.uint8)})
        with self.assertRaises(ValueError):
            summarize(self.x, {a: v for a, v in self.h.items() if a != k})
        with self.assertRaises(ValueError):
            summarize({**self.x, ("single", "extra"): self.x[k]}, self.h)

    def test_report_rejects_tampering(self):
        for path, value in [
            (("checks", "credit_specific"), False),
            (("levels", 0, "correct"), 0),
            (("loss", "effects", 2, "descriptive"), True),
            (("loss", "effects", 5, "mean"), .1),
            (("loss", "effects", 6, "domains", "QA"), 1.),
            (("loss", "effects", 11, "wins"), 65),
            (("hit", "effects", 7, "simultaneous"), [-1., 1.]),
            (("hit", "effects", 5, "fixed"), 0),
            (("hit", "effects", 10, "broken"), 0),
        ]:
            modified = deepcopy(self.result)
            node = modified
            for k in path[:-1]:
                node = node[k]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate(modified)

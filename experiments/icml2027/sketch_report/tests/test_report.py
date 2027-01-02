"""Generated document panels and an independent stratified frequency bootstrap."""

import json
import unittest

import numpy as np

from sketch_report import render, summarize


def fixture():
    rng = np.random.default_rng(81)
    means = dict(native=3., calibrated=2.03, contextual=1.98, L=2.02, S=2.01, F=2.004, R=2.)
    rows, cols = np.indices((64, 256))
    base = rows % 4 * .13 + cols / 5000
    loss = {k: base + v + rng.normal(0, .0005, (64, 1)) for k, v in means.items()}
    hit = {k: (cols % 8 == 4) for k in means}
    hit["R"][:, 4] = False
    hit["R"][:, 0:2] = True
    flags = {}
    for j, k in enumerate("LSFR"):
        reserved = (cols == 0) & (rows % 4 != 1)
        flags[k] = dict(repeated=(cols % 3 == 0), reserved=reserved,
                        offered=((cols <= 4+j) | hit["native"]) & ~reserved)
    return loss, hit, flags


def independent_bootstrap(docs):
    """Count whole-document draws and multiply frequencies by every column at once."""
    rng = np.random.Generator(np.random.PCG64(177313))
    boot = np.empty((20000, 7))
    for start in range(0, 20000, 500):
        selected = rng.integers(0, 16, size=(500, 4, 16))
        indices = 4*selected + np.arange(4)[None, :, None] + 64*np.arange(500)[:, None, None]
        counts = np.bincount(indices.ravel(), minlength=500*64).reshape(500, 64)
        boot[start:start+500] = (counts / 64) @ docs
    se = np.std(boot, axis=0, ddof=1)
    z = np.abs(boot - docs.mean(axis=0)) / se
    return se, np.percentile(boot, [2.5, 97.5], axis=0), np.percentile(z.max(axis=1), 95)


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()
        cls.summary = summarize(*cls.data)

    def test_all_seven_paired_contrasts(self):
        s = self.summary
        self.assertEqual((s["targets"], s["documents"], s["draws"], s["seed"]), (16384, 64, 20000, 177313))
        pairs = [("native", "R"), ("calibrated", "R"), ("L", "S"), ("S", "F"),
                 ("S", "R"), ("F", "R"), ("R", "contextual")]
        self.assertEqual([(e["left"], e["right"]) for e in s["effects"]], pairs)
        mean = {k: x.mean(axis=1) for k, x in self.data[0].items()}
        docs = np.column_stack([mean[a]-mean[b] for a, b in pairs])
        sd, interval, critical = independent_bootstrap(docs)
        self.assertAlmostEqual(critical, s["critical"], places=9)
        for j, effect in enumerate(s["effects"]):
            value = docs[:, j].mean()
            self.assertAlmostEqual(effect["mean"], value)
            self.assertAlmostEqual(effect["sd"], sd[j])
            self.assertAlmostEqual(effect["mean"], np.mean(list(effect["domains"].values())))
            for i, d in enumerate(("English", "Chinese", "math", "QA")):
                self.assertAlmostEqual(effect["domains"][d], docs[i::4, j].mean())
            np.testing.assert_allclose(effect["pointwise"], interval[:, j], atol=2e-14, rtol=0)
            np.testing.assert_allclose(effect["simultaneous"], value + np.array([-1, 1])*sd[j]*critical,
                                       atol=2e-13, rtol=0)
        self.assertEqual(s["checks"], dict(feedback=True, calibrated=True, retention=True))

    def test_wins_regressions_and_overlapping_groups(self):
        s = self.summary
        r = s["readers"]["R"]
        self.assertEqual((r["wins"], r["regressions"], r["hits"]), (128, 64, 64*33))
        self.assertEqual(r["hit_change_pp"], 100 / 256)
        self.assertAlmostEqual(r["nll"], self.data[0]["R"].mean())
        for d in ("English", "Chinese", "math", "QA"):
            self.assertEqual(r["domains"][d]["wins"], 32)
            self.assertEqual(r["domains"][d]["regressions"], 16)
        groups = s["diagnostics"]["R"]
        self.assertEqual(groups["reserved"]["targets"], 48)
        self.assertEqual(groups["reserved"]["wins"], 48)
        self.assertEqual(groups["unsupported"]["wins"], 48)
        self.assertEqual(groups["repeated"]["wins"], 64)
        self.assertEqual(groups["unsupported"]["targets"], 64*217+48)
        empty = groups["reserved"]["domains"]["Chinese"]
        self.assertEqual((empty["hits"], empty["targets"]), (0, 0))
        self.assertIsNone(empty["hit_rate"])
        self.assertIsNone(empty["nll"])

    def test_thresholds_and_interval_direction(self):
        loss, hit, flags = fixture()
        # Positive, precise gains that fall short of the required magnitude.
        loss["F"] -= .003
        loss["calibrated"] -= .024
        loss["contextual"] -= .04
        weak = summarize(loss, hit, flags)
        self.assertTrue(all(weak["effects"][i]["simultaneous"][0] > 0 for i in (1, 5)))
        self.assertFalse(any(weak["checks"].values()))
        # Means pass all margins, but the three relevant joint bounds cross their cutoffs.
        loss, hit, flags = fixture()
        for name in ("F", "calibrated", "contextual"):
            loss[name][:32] += .3
            loss[name][32:] -= .3
        noisy = summarize(loss, hit, flags)
        self.assertGreater(noisy["effects"][5]["mean"], .002)
        self.assertGreater(noisy["effects"][1]["mean"], .01)
        self.assertLess(noisy["effects"][6]["mean"], .05)
        self.assertFalse(any(noisy["checks"].values()))

    def test_fixed_groups_and_empty_subsets(self):
        loss, hit, flags = fixture()
        for k, x in loss.items():
            x[:] = 2. if k in ("R", "contextual") else 3.
        for mask in flags.values():
            mask["offered"][:] = True
            mask["reserved"][:] = False
        s = summarize(loss, hit, flags)
        self.assertIsNone(s["critical"])
        self.assertTrue(all(e["descriptive"] for e in s["effects"]))
        self.assertFalse(any(s["checks"].values()))
        self.assertEqual(s["diagnostics"]["F"]["unsupported"]["targets"], 0)
        self.assertIn("Fixed, descriptive", render(s))

    def test_reject_malformed_fields_and_inconsistent_masks(self):
        loss, hit, flags = fixture()
        for invalid in (np.ones((63, 256)), np.full((64, 256), np.nan), np.full((64, 256), -.1),
                        np.ones((64, 256), np.float32), np.ma.masked_array(loss["L"])):
            with self.assertRaises(ValueError):
                summarize({**loss, "L": invalid}, hit, flags)
        with self.assertRaises(ValueError):
            summarize({**loss, "extra": loss["L"]}, hit, flags)
        with self.assertRaises(ValueError):
            summarize(loss, {**hit, "native": hit["native"].astype(np.uint8)}, flags)
        for key, value in (("offered", np.ones((64, 256), bool)), ("repeated", ~flags["R"]["repeated"]),
                           ("reserved", ~flags["R"]["reserved"]), ("offered", np.zeros((64, 256)))):
            with self.assertRaises(ValueError):
                summarize(loss, hit, {**flags, "R": {**flags["R"], key: value}})
        with self.assertRaises(ValueError):
            summarize(loss, hit, {k: v for k, v in flags.items() if k != "S"})

    def test_json_contains_aggregates_only_and_markdown_is_complete(self):
        s = json.loads(json.dumps(self.summary, allow_nan=False))
        def visit(x):
            if isinstance(x, list):
                self.assertLessEqual(len(x), 7)
                for item in x:
                    visit(item)
            if isinstance(x, dict):
                for item in x.values():
                    visit(item)
        visit(s)
        md = render(s)
        self.assertEqual(md, render(json.loads(json.dumps(s, sort_keys=True))))
        for e in s["effects"]:
            self.assertIn(e["left"] + " − " + e["right"], md)
        for d in ("English", "Chinese", "math", "QA"):
            self.assertIn(f"<summary>{d} results</summary>", md)
        for text in ("Wins", "Regressions", "unsupported", "reserved", "repeated", "20,000", "177313"):
            self.assertIn(text, md)

import json
import unittest

import numpy as np

from cache_131_stats import summarize


def fixture():
    base = np.full((36, 2, 2, 256), 8.0)
    values = np.full((36, 2, 2, 4, 3, 256), 8.0)
    old = np.zeros((36, 2, 256), dtype=bool)
    return base, values, old


def independent(delta):
    # Count ordinary reciprocal pairs in each stratum and weight their totals.
    rng = np.random.default_rng(42)
    totals = np.zeros(10000)
    for part in (delta[:3], delta[3:]):
        n = len(part)
        sampled = rng.integers(n, size=(10000, n))
        weights = np.zeros((10000, n))
        np.add.at(weights, (np.arange(10000)[:, None], sampled), 1)
        totals += weights @ part.reshape(n, -1).sum(axis=1)
    return np.quantile(totals / 18432, [0.025, 0.975])


class TestStats(unittest.TestCase):
    def test_policy_scope_and_change(self):
        base, v, old = fixture()
        old[:, :, ::2] = True
        earlier = fixture()
        earlier[2][:] = old
        base[:, :, 1] = 7.0
        for i in range(2):
            for j in range(3):
                full = 3.0 - j / 4 - i * (j + 1) / 4
                v[:, :, i, 0, j] = full + 1.0
                v[:, :, i, 1, j] = full + j / 8
                v[:, :, i, 2, j] = full
                v[:, :, i, 3, j] = full - 0.25
        report = summarize(base, v, old, earlier)
        self.assertEqual(report["change"], report["scores"])
        self.assertEqual(report["cluster_counts"], dict(en=3, math=33))
        self.assertEqual(report["old_coverage"]["active_targets"], 9216)
        self.assertEqual(report["targets"], 18432)
        json.dumps(report, allow_nan=False)
        scope = report["scores"]["scope"]
        self.assertEqual(scope["base"]["mean"], 1.0)
        for i, name in enumerate(("neural65", "neural131")):
            table = report["scores"][name]
            for j, rule in enumerate(("fixed", "static", "posterior")):
                self.assertEqual(scope[rule]["mean"], (j + 1) / 4)
                self.assertEqual(table[rule + "_length"]["mean"], j / 8)
                self.assertEqual(table[rule + "_nominal"]["mean"], 1.0)
                self.assertEqual(table[rule + "_swap"]["mean"], -0.25)
                full = 3.0 - j / 4 - i * (j + 1) / 4
                self.assertEqual(table[rule + "_gain"]["mean"], 8 - i - full)
            self.assertEqual(table["over_fixed"]["mean"], (i + 1) / 2)
            self.assertEqual(table["over_static"]["mean"], (i + 1) / 4)
            self.assertEqual(table["extra"]["mean"], 0.25)
            self.assertEqual(table["older_correct"]["mean"], 0.125)
            self.assertEqual(table["remaining"]["mean"], 0.125)

    def test_unbalanced_domains_paired_changes_and_signs(self):
        base, v, old = fixture()
        prev = fixture()
        old[:, 1, 0] = True
        prev[2][:] = old
        # Both directions have large shared shifts. Pair 0 cancels exactly.
        common = np.arange(36)[:, None] / 16
        delta = np.arange(36)[:, None] / 8 + np.array([1.0, -1.0])
        delta[1:3] *= -1
        v[:, :, 0, 1, 2, 0] += common + delta
        prev[1][:, :, 0, 1, 2, 0] += common
        out = summarize(base, v, old, prev)
        cell = out["change"]["neural65"]["posterior_length"]
        token = np.zeros_like(old, dtype=float)
        token[:, :, 0] = delta
        self.assertAlmostEqual(cell["mean"], token.mean())
        self.assertAlmostEqual(cell["by_domain"]["en"], token[:3].mean())
        self.assertAlmostEqual(cell["by_domain"]["math"], token[3:].mean())
        self.assertEqual((cell["positives"], cell["negatives"], cell["ties"]), (33, 2, 1))
        self.assertEqual(cell["active_pairs"], 36)
        self.assertEqual(cell["active_targets"], 71)
        self.assertEqual(cell["active_recipients"], 71)
        dropped = [np.delete(token, i, axis=0).mean() for i in range(36)]
        np.testing.assert_allclose(cell["omit_pair"], [min(dropped), max(dropped)], atol=1e-14)
        np.testing.assert_allclose(cell["ci95"], independent(token), rtol=0, atol=1e-14)
        terms = out["change"]["neural65"]
        self.assertAlmostEqual(terms["older_correct"]["mean"], np.where(old, token, 0.0).mean())
        self.assertAlmostEqual(terms["remaining"]["mean"], np.where(old, 0.0, token).mean())
        self.assertAlmostEqual(
            terms["remaining"]["mean"] + terms["older_correct"]["mean"], cell["mean"]
        )
        self.assertEqual(out["scores"]["neural131"]["older_correct"]["active_targets"], 0)
        self.assertEqual(out["scores"]["scope"]["posterior"]["ties"], 36)

    def test_identical_inputs_and_tolerance(self):
        base, v, old = fixture()
        v[:, :, 0, 2, 2] += 5e-13
        out = summarize(base, v, old)
        self.assertNotIn("change", out)
        self.assertEqual(out["old_coverage"]["active_pairs"], 0)
        cell = out["scores"]["neural65"]["posterior_length"]
        self.assertLess(cell["mean"], 0)
        self.assertEqual(cell["active_pairs"], 0)
        self.assertEqual(cell["ties"], 36)
        self.assertEqual(out["scores"]["neural65"]["older_correct"]["ci95"], [0.0, 0.0])

    def test_bad_dimensions_dtypes_losses_and_history(self):
        base, v, old = fixture()
        for bad in (
            (base[:35], v, old),
            (np.ma.masked_array(base, mask=True), v, old),
            (base, v[:, :, :, :3], old),
            (base, v, old[:, 0]),
            (base.astype("f4"), v, old),
            (base, v.astype("f4"), old),
            (base, v, old.astype("i1")),
            (base, v, old, (base, v)),
            (base, v, old, (base, v, ~old)),
        ):
            with self.assertRaises(ValueError):
                summarize(*bad)
        for scores in (base, v):
            for bad in (float("inf"), float("nan"), -1.0):
                scores.flat[0] = bad
                with self.assertRaises(ValueError):
                    summarize(base, v, old)
                scores.flat[0] = 8.0

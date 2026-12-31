"""Only synthetic negative log likelihoods and generated flags."""

import json
import math
import unittest

import numpy as np

from scope_stats import summarize


def same(loss=2.0):
    return (
        np.full((36, 2, 2, 4, 8, 32), loss),
        np.full((36, 2, 8, 32), loss),
        np.zeros((36, 2, 2, 8), dtype=bool),
    )


class Scope(unittest.TestCase):
    def test_no_change_and_exact_equality(self):
        report = summarize(*same(1e-25))
        json.dumps(report, allow_nan=False)
        self.assertNotIn("change", report)
        now = report["current"]
        self.assertFalse(any(now["criteria"].values()))
        for stage in ("all", "first", "later"):
            effects = now["effects"][stage]
            self.assertEqual(effects["original_global_gain"]["ci95"], [0.0, 0.0])
            detail = now["addresses"]["original"]["slots"][stage]["global"]
            self.assertIsNone(detail["changed_mean"])
            self.assertEqual(detail["changed_blocks"], [0, 0, 0])
            self.assertEqual(detail["all_pairs"], [0, 36, 0])

    def test_matched_mixtures_and_acceptance(self):
        x, s, m = same(-math.log(0.25))
        m[:] = True
        x[:, 0, 0, 0] = x[:, 1, 0, 1] = -math.log(0.8)
        x[:, 1, 0, 0] = x[:, 0, 0, 1] = -math.log(0.2)
        x[:, :, 1, 0] = -math.log(0.1)
        x[:, :, 1, 1] = -math.log(0.3)
        x[:, :, :, 2] = x[:, :, :, 0].astype(np.float32)
        now = summarize(x, s, m)["current"]
        self.assertTrue(all(now["criteria"].values()))
        all_scores = now["effects"]["all"]
        expected = math.log(0.5 / 0.4)
        self.assertAlmostEqual(all_scores["original_global_gain"]["mean"], expected)
        self.assertAlmostEqual(all_scores["original_restricted_gain"]["mean"], expected)
        np.testing.assert_allclose(all_scores["original_global_gain"]["ci95"], [expected] * 2)
        self.assertAlmostEqual(all_scores["mixed_identity"]["mean"], math.log(0.5 / 0.2))
        complete = -np.log((np.exp(-x[:, :, 0, 0]) + np.exp(-s)) / 2)
        self.assertAlmostEqual(
            all_scores["original_complete_gain"]["mean"], complete.mean() - math.log(2)
        )
        deployed = -np.log((np.exp(-x[:, :, 0, 2]) + np.exp(-s)) / 2)
        self.assertAlmostEqual(all_scores["original_complete_fp32"]["mean"], deployed.mean())
        self.assertGreater(now["rounding"]["original"]["max_abs"], 0)
        self.assertEqual(
            now["addresses"]["original"]["slots"]["all"]["global"]["changed_blocks"], [288, 0, 288]
        )

    def test_zero_lower_limit_and_signed_contributions(self):
        x, s, m = same()
        m[:3, :, 0, 0] = True
        x[:3, :, 0, 0, 0, 0] = 6.0
        # Previous two methods coincide on every other block.
        now = summarize(x, s, m)["current"]
        gates = now["criteria"]
        self.assertTrue(gates["original_global_gain"])
        self.assertFalse(gates["original_restricted_gain"])
        self.assertFalse(gates["mixing"] or gates["joint"])
        first = now["addresses"]["original"]["slots"]["first"]
        self.assertEqual(first["affected_targets"], 6)
        self.assertEqual(first["global"]["changed_tokens"], [6, 0, 0])
        expected = 4 + math.log((1 + math.exp(-4)) / 2)
        self.assertAlmostEqual(first["global"]["changed_mean"], expected)
        self.assertAlmostEqual(first["global"]["positive"], 6 * expected / 576)
        self.assertAlmostEqual(
            now["effects"]["all"]["original_global_gain"]["mean"], 6 * expected / 18432
        )
        self.assertEqual(now["effects"]["later"]["original_global_gain"]["mean"], 0.0)
        self.assertEqual(now["effects"]["all"]["original_global_gain"]["by_domain"]["math"], 0.0)

    def test_change_keeps_two_directions_and_domain_draws(self):
        early = same()
        x, s, m = same()
        early[2][0, 0, 0, 0] = True
        m[2, 1, 0, 1] = True
        extra = np.arange(36, dtype=float)
        for r, sign in enumerate((1, -1)):
            x[:, r, 1, :2, :, 0] += extra[:, None, None] + sign
        out = summarize(x, s, m, previous=early)
        json.dumps(out, allow_nan=False)
        delta = out["change"]
        changes = delta["effects"]
        self.assertEqual(changes["first"]["mixed_identity"]["by_domain"], dict(en=1.0, math=19.0))
        self.assertAlmostEqual(changes["all"]["mixed_identity"]["mean"], 17.5 / 32)
        self.assertEqual(changes["later"]["mixed_identity"]["mean"], 0.0)
        self.assertEqual(
            delta["transitions"]["original"],
            dict(both=0, neither=574, previous_only=1, current_only=1),
        )
        rng = np.random.default_rng(42)
        sampled = (
            rng.integers(0, 3, size=(10000, 3)).sum(1)
            + rng.integers(3, 36, size=(10000, 33)).sum(1)
        ) / 36
        np.testing.assert_allclose(
            changes["first"]["mixed_identity"]["ci95"], np.quantile(sampled, [0.025, 0.975])
        )
        self.assertFalse(out["current"]["criteria"]["extension"])

    def test_low_probability_and_negative_checks(self):
        x, s, m = same(10000.0)
        x[:, :, 0, 1] = 0.0
        with self.assertRaises(ValueError):
            summarize(x, s, m)
        m[:, :, 0] = True
        out = summarize(x, s, m)["current"]
        self.assertAlmostEqual(out["effects"]["all"]["original_mixed"]["mean"], math.log(2))
        for raw, short, mask in (
            (x[:35], s, m),
            (x, s.astype(np.float32), m),
            (x, s, m.astype(int)),
            (x, s, m[:, :, :, :7]),
        ):
            with self.assertRaises(ValueError):
                summarize(raw, short, mask)
        for bad in (np.inf, np.nan, -1.0):
            x[-1, -1, -1, -1, -1, -1] = bad
            with self.assertRaises(ValueError):
                summarize(x, s, m)

"""Only generated score sequences, ordered as 36 reciprocal pairs."""

import json
import math
import unittest
from unittest import mock

import numpy as np

import guard_stats
from guard_risk import MATERIAL, TOL, _summary, summarize

BETA = math.exp(-math.log(2) / 4)
R = 1 - BETA


def panel():
    return np.full((36, 2, 2, 4, 3, 256), 4.0), np.full((36, 2, 2, 2, 256), 4.0)


def inputs(v, s):
    """Construct token scores by differencing log prefix likelihoods."""
    f = v[..., 2:4, 2, :]
    b = np.broadcast_to(v[..., 1, 2, None, :], f.shape)

    def mixture(*paths):
        ll = np.logaddexp.reduce([math.log(w) - x.cumsum(axis=-1) for x, w in paths])
        return -np.diff(ll, axis=-1, prepend=0.0)

    return (
        v,
        mixture((b, 0.5), (f, 0.5)),
        s,
        mixture((b, 0.5), (s, 0.5)),
        mixture((b, BETA), (f, R / 2), (s, R / 2)),
    )


class Risk(unittest.TestCase):
    def test_independent_ordinary_probabilities(self):
        v, s = panel()
        rng = np.random.default_rng(56)
        f = v[..., 2:4, 2, :]
        for x in (f, s):
            x[..., :8] += rng.integers(-4, 5, size=x[..., :8].shape) / 8
        data = inputs(v, s)
        for x in data:
            x.flags.writeable = False
        result = summarize(*data)
        json.dumps(result, allow_nan=False)
        self.assertLess(max(result["max_sequence_error_nats"].values()), 1e-9)
        self.assertEqual(result["cluster_counts"], {"en": 3, "math": 33})
        # The first eight likelihood ratios have a small dynamic range.
        full, child = (np.prod(np.exp(4 - x[..., 0, :8]), axis=-1) for x in (f, s))
        u, v = BETA + R * full, BETA + R * child
        g = (u + v) / 2
        ratios = dict(
            guarded=g,
            full_budget=u,
            strict_budget=v,
            original=(1 + full) / 2,
            strict=(1 + child) / 2,
            over_full_budget=g / u,
        )
        for i, width in enumerate(("neural65", "neural131")):
            scores = result["scores"][width]
            self.assertEqual(set(scores), set(ratios))
            for name, raw in ratios.items():
                recipients = np.log(raw[:, :, i]) / 256
                harms = np.clip(-recipients, 0, None)
                pairs = recipients.mean(1)
                ranked = sorted(pairs, reverse=True)
                pos = [p for p in ranked if p > TOL]
                leave = [np.delete(pairs, k).mean() for k in range(36)]
                row = scores[name]
                self.assertAlmostEqual(row["mean"], recipients.mean())
                self.assertAlmostEqual(row["total_nats"], recipients.sum() * 256)
                self.assertAlmostEqual(row["median"], np.median(pairs))
                self.assertAlmostEqual(row["mean_without_best"], np.mean(ranked[1:]))
                self.assertAlmostEqual(row["mean_without_top_three"], np.mean(ranked[3:]))
                self.assertAlmostEqual(row["top_one_share"], pos[0] / sum(pos))
                self.assertAlmostEqual(row["top_three_share"], sum(pos[:3]) / sum(pos))
                np.testing.assert_allclose(
                    row["omit_pair"], [min(leave), max(leave)], rtol=0, atol=1e-15
                )
                self.assertEqual(row["regressions"], np.count_nonzero(harms > TOL))
                self.assertEqual(row["material_harms"], np.count_nonzero(harms > MATERIAL))
                self.assertAlmostEqual(row["mean_positive_increase"], harms.mean())
                self.assertAlmostEqual(row["max_positive_increase"], harms.max())
                self.assertEqual(row["positives"], len(pos))
                self.assertEqual(row["negatives"], np.count_nonzero(pairs < -TOL))
                self.assertEqual(row["ties"], np.count_nonzero(abs(pairs) <= TOL))
                self.assertAlmostEqual(row["by_domain"]["en"], pairs[:3].mean())
                self.assertAlmostEqual(row["by_domain"]["math"], pairs[3:].mean())

    def test_single_pair_and_reciprocal_cancellation(self):
        v, s = panel()
        v[0, :, :, 2, 2, 0] = 1.0
        s[0, :, :, 0, 0] = 1.0
        scores = summarize(*inputs(v, s))["scores"]["neural65"]
        for name, row in scores.items():
            if name == "over_full_budget":
                self.assertEqual(row["ties"], 36)
                self.assertIsNone(row["top_one_share"])
                self.assertIsNone(row["top_three_share"])
            else:
                self.assertEqual((row["positives"], row["ties"]), (1, 35))
                self.assertEqual((row["top_one_share"], row["top_three_share"]), (1.0, 1.0))
                self.assertEqual(row["mean_without_best"], 0)
                self.assertEqual(row["mean_without_top_three"], 0)
                self.assertAlmostEqual(row["mean"] * 12, row["by_domain"]["en"])
        d = np.zeros((36, 2))
        d[0] = [-1.0, 1.0]
        row = _summary(d)
        self.assertEqual(row["ties"], 36)
        self.assertEqual(row["regressions"], 1)
        self.assertAlmostEqual(row["mean_positive_increase"], 1 / 72)
        self.assertIsNone(row["top_one_share"])

    def test_ties_no_positive_mass_and_strict_material_cut(self):
        d = np.full((36, 2), -0.0)
        d[0] = [TOL, TOL]
        d[1] = [-TOL, -TOL]
        d[2] = [-MATERIAL, -math.nextafter(MATERIAL, math.inf)]
        row = _summary(d)
        self.assertEqual((row["ties"], row["negatives"], row["positives"]), (35, 1, 0))
        self.assertEqual((row["material_harms"], row["regressions"]), (1, 2))
        self.assertIsNone(row["top_three_share"])
        self.assertGreater(row["mean_positive_increase"], 2 * MATERIAL / 72)
        neg = _summary(np.full((36, 2), -0.25))
        self.assertEqual(neg["mean_without_top_three"], -0.25)
        self.assertIsNone(neg["top_one_share"])

    def test_large_common_gain_and_swapped_isolation(self):
        v, s = panel()
        v[..., 1, 2, 0] = 1200.0
        v[..., 2, 2, 0] = 1.0
        s[..., 0, 0] = 2.0
        v[..., 3, 2, 0] = 8.0
        s[..., 1, 0] = 7.0
        result = summarize(*inputs(v, s))
        expected = math.log((1 + math.exp(-1)) / 2) / 256
        for table in result["scores"].values():
            self.assertAlmostEqual(table["over_full_budget"]["mean"], expected)
            self.assertEqual(table["over_full_budget"]["regressions"], 72)
            self.assertEqual(table["guarded"]["regressions"], 0)
        v[..., 3, 2, 0] = 3.0
        self.assertEqual(result["scores"], summarize(*inputs(v, s))["scores"])

    def test_bad_histories_and_independent_endpoint_disagreement(self):
        data = inputs(*panel())
        data[-1][0, 1, 0, 1, 5] += 1e-3
        with self.assertRaises(ValueError):
            summarize(*data)
        data = inputs(*panel())
        with self.assertRaises(ValueError):
            summarize(data[0].astype(np.float32), *data[1:])
        checked = guard_stats._effects(*data)
        checked[0]["over_strict_budget"][24, 1, 1, 71] += 2e-9
        with mock.patch.object(guard_stats, "_effects", return_value=checked):
            with self.assertRaisesRegex(ValueError, "sequence likelihood"):
                summarize(*data)

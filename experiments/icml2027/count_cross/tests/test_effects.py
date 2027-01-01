"""Generated checks with an independent integer-draw bootstrap of whole pairs."""

import json
from unittest import TestCase
import numpy as np

from count_cross.effects import comparison, measure


def panel(values):
    a = np.zeros((36, 2, 2, 4, 2, 8, 32), dtype=np.float32)
    a[:] = np.asarray(values, dtype=np.float32)[:, None, None, None]
    return a


class TestComparison(TestCase):
    def test_axes_signs_and_criteria(self):
        a = panel([10, 4, 8, 7])
        a[:, :, 1, :, 0] = np.array([11, 9, 6, 8])[:, None, None]
        a[:, :, :, :, 1] = np.array([7, 10, 8, 9])[:, None, None]
        out = comparison(panel([6] * 4), a)
        json.dumps(out, allow_nan=False)
        self.assertEqual(out["criteria"], dict(interaction=True, count_only=True,
                                                half_at_both=True))
        expected = dict(
            full=10, half=4, cross=8, count=7, full_exchanged=11, half_exchanged=9,
            cross_exchanged=6, count_exchanged=8, count_full=2, count_half=3,
            decay_full=3, decay_reduced=4, interaction=1, identity=-2,
            identity_half=5, identity_gain=7,
        )
        for region in ("all", "first", "later"):
            rows = out["primary"][region]
            for name, value in expected.items():
                self.assertEqual(rows["live." + name]["mean"], value)
            self.assertEqual(rows["off.decay_full"]["negative"], 36)
            self.assertEqual(rows["off.identity_gain"]["ties"], 36)
            self.assertEqual(out["change"][region]["live.count"]["mean"], 1)

    def test_criteria_require_strict_lower_limits(self):
        old = panel([10, 4, 8, 7])
        for values, flags in (
            ([9, 6, 9, 9], (True, False, False)),   # F = X = C
            ([9, 7, 7, 8], (False, True, False)),  # H = X
            ([9, 6, 7, 8], (False, True, True)),   # additive effects
        ):
            out = comparison(old, panel(values))
            self.assertEqual(out["criteria"], dict(zip(
                ("interaction", "count_only", "half_at_both"), flags, strict=True)))
        # One positive math pair gives a positive mean with a zero lower bound.
        new = panel([9, 6, 7, 8])
        new[3, :, 0, 3, 0] += 1
        out = comparison(old, new)
        self.assertGreater(out["primary"]["all"]["live.interaction"]["mean"], 0)
        self.assertFalse(out["criteria"]["interaction"])

    def test_integer_draws_and_paired_change(self):
        rng = np.random.default_rng(735)
        a = rng.uniform(1, 8, (36, 2, 2, 4, 2, 8, 32)).astype(np.float32)
        b = a.copy()
        b[::2, 0, 0, 2, 1, :, 0] += 2
        b[1::2, 1, 0, 3, 1, :, 1:] -= 0.25
        out = comparison(a, b)
        draws = np.random.Generator(np.random.PCG64(42))
        ids = np.column_stack([draws.integers(3, size=(10000, 3)),
                               draws.integers(3, 36, size=(10000, 33))])
        for region, slots in (("all", slice(None)), ("first", slice(1)),
                              ("later", slice(1, None))):
            def paired(z):
                p = z[:, :, 0, :, 1, :, slots].astype(np.float64).mean((1, 3, 4))
                return p[:, 2] - p[:, 1] - p[:, 0] + p[:, 3]

            early, late = paired(a), paired(b)
            for key, x in (("earlier", early), ("primary", late), ("change", late - early)):
                row = out[key][region]["off.interaction"]
                ci = np.percentile(x[ids].mean(1), [2.5, 97.5])
                np.testing.assert_allclose(row["ci95"], ci, rtol=0, atol=1e-12)
                self.assertAlmostEqual(row["mean"], x.mean())
                self.assertAlmostEqual(row["by_domain"]["en"], x[:3].mean())
                self.assertAlmostEqual(row["by_domain"]["math"], x[3:].mean())
                self.assertEqual(row["positive"], int((x > 1e-12).sum()))
                self.assertEqual(row["negative"], int((x < -1e-12).sum()))
            self.assertEqual(out["change"][region]["live.interaction"]["ties"], 36)

    def test_incomplete_or_invalid(self):
        x = panel([5] * 4)
        for bad in (None, x[:-1], x.astype(np.float64), x[..., :31]):
            with self.assertRaises(ValueError):
                measure(bad)
        for bad in (-1, np.inf, np.nan):
            x.flat[-1] = bad
            with self.assertRaises(ValueError):
                measure(x)

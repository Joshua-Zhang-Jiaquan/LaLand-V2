"""Generated cells only. Check the signed estimands and paired resampling bound."""

from fractions import Fraction
import json
import unittest

import numpy as np

from query_blend import CONTRASTS, VIEWS
from query_blend.mass import audit


def effects(documents):
    """Independent expression of the 12 signed NLL contrasts."""
    view = dict(zip(VIEWS, documents, strict=True))
    ctx, cf, ci, pf, pi = (
        "contextual",
        "mix.credit.final",
        "mix.credit.initial",
        "mix.plain.final",
        "mix.plain.initial",
    )
    s = {p: y for (m, p), y in view.items() if m == "single"}
    d = [s[p] - view["intact", p] for p in (ctx, cf, ci, pf, pi)]
    return np.stack(
        [
            *d,
            d[1] - d[0],
            d[1] - d[3],
            s[ctx] - s[cf],
            s[pf] - s[cf],
            s[ci] - s[cf],
            s["credit.final"] - s[cf],
            s[pi] - s[pf],
        ]
    )


class MassAudit(unittest.TestCase):
    def setUp(self):
        self.x = np.ones((18, 64, 256), dtype=np.float64)
        self.e = np.zeros((2, 64), dtype=np.float64)

    def test_unchanged_and_public(self):
        self.x[0, 0, 0] = -0.0
        self.x.flags.writeable = self.e.flags.writeable = False
        s = audit(self.x, self.e)
        self.assertEqual(s, json.loads(json.dumps(s, sort_keys=True, allow_nan=False)))
        self.assertEqual([(r["mode"], r["path"]) for r in s["views"]], list(VIEWS))
        self.assertEqual([r["contrast"] for r in s["contrasts"]], list(CONTRASTS))
        self.assertEqual(
            set(s["views"][0]),
            {"mode", "path", "negative_count", "raw_mean", "clamped_mean", "mean_lift"},
        )
        self.assertEqual(
            set(s["contrasts"][0]),
            {"contrast", "raw_mean", "clamped_mean", "change", "replicate_bound"},
        )
        for key in (
            "negative_count",
            "max_mean_lift",
            "max_document_mean_lift",
            "max_abs_point_change",
            "replicate_bound",
        ):
            self.assertEqual(s[key], 0)
        self.assertIn("roundoff", s["rationale"])

    def test_actual_document_and_mode_not_global_ceiling(self):
        self.e[1, 13] = 5e-6
        self.e[0, 21] = 8.75e-10
        for view, mode, doc in ((8, 0, 21), (9, 1, 13), (17, 1, 13), (0, 0, 13)):
            floor = -np.log1p(self.e[mode, doc]) - 1e-14
            self.x[view, doc, -1] = floor
            s = audit(self.x, self.e)
            self.assertEqual(s["min_raw_loss"], floor)
            self.assertEqual(s["max_mass_error"], 5e-6)
            self.assertEqual(s["negative_count"], 1)
            self.x[view, doc, -1] = np.nextafter(floor, -np.inf)
            with self.assertRaises(ValueError):
                audit(self.x, self.e)
            self.x.fill(1.0)
        for v, d in ((9, 12), (8, 13), (16, 21)):
            self.x[v, d, 0] = -1e-10
            with self.assertRaises(ValueError):
                audit(self.x, self.e)
            self.x.fill(1.0)

    def test_exact_dyadic_lifts_and_all_directions(self):
        self.e.fill(5e-6)
        rng = np.random.default_rng(391)
        scale = 2.0**-23
        for i in range(18):
            self.x[i, :, 0 : i + 1] = -scale * rng.integers(1, 32, size=(64, i + 1))
        x, e = self.x.copy(), self.e.copy()
        s = audit(self.x, self.e)
        np.testing.assert_array_equal(self.x, x)
        np.testing.assert_array_equal(self.e, e)
        raw = x.mean(axis=2)
        zero = np.maximum(x, 0.0).mean(axis=2)
        lifts = zero - raw
        for i, row in enumerate(s["views"]):
            self.assertEqual(row["negative_count"], 64 * (i + 1))
            self.assertEqual(row["raw_mean"], raw[i].mean())
            self.assertEqual(row["clamped_mean"], zero[i].mean())
            self.assertEqual(row["mean_lift"], lifts[i].mean())
        self.assertEqual(s["negative_count"], 64 * sum(range(1, 19)))
        self.assertEqual(s["max_mean_lift"], lifts.mean(axis=1).max())
        self.assertEqual(s["max_document_mean_lift"], lifts.max())
        changes = effects(zero) - effects(raw)
        for i, row in enumerate(s["contrasts"]):
            self.assertEqual(row["raw_mean"], effects(raw)[i].mean())
            self.assertEqual(row["clamped_mean"], effects(zero)[i].mean())
            self.assertEqual(row["change"], changes[i].mean())
        self.assertEqual(s["max_abs_point_change"], np.abs(changes.mean(axis=1)).max())
        bounds = np.array([r["replicate_bound"] for r in s["contrasts"]])
        self.assertEqual(s["replicate_bound"], bounds.max())
        # Extremal resamples repeat one document in each domain 16 times.
        strata = changes.reshape(12, 16, 4)
        endpoints = np.stack([strata.min(axis=1).mean(axis=1), strata.max(axis=1).mean(axis=1)])
        np.testing.assert_array_equal(bounds, np.abs(endpoints).max(axis=0))
        for _ in range(100):
            draw = 4 * rng.integers(16, size=(4, 16)) + np.arange(4)[:, None]
            self.assertTrue(np.all(np.abs(changes[:, draw.ravel()].mean(axis=1)) <= bounds))

    def test_directional_domain_cancellation(self):
        a = 2.0**-21
        self.e.fill(5e-6)
        # For D(contextual) the domains have signed extrema [1,3], [-4,-2],
        # [0,5], [-1,0] times a. Both signs can occur within one draw.
        for d, value in enumerate((1, -4, 0, -1, 3, -2, 5, 0)):
            self.x[0 if value >= 0 else 9, d::8, :] = -abs(value) * a
        s = audit(self.x, self.e)
        self.assertEqual(s["contrasts"][0]["replicate_bound"], 1.5 * a)
        self.assertEqual(s["max_document_mean_lift"], 5 * a)
        self.assertEqual(s["contrasts"][5]["change"], -s["contrasts"][0]["change"])

    def test_small_lifts_and_outward_rounding(self):
        self.x[0, 0, 0] = -1.0e-20
        s = audit(self.x, self.e)
        first = s["views"][0]
        self.assertEqual(first["raw_mean"], first["clamped_mean"])
        self.assertEqual(first["mean_lift"], 1.0e-20 / (256 * 64))
        self.assertEqual(s["contrasts"][0]["change"], first["mean_lift"])
        # Add a second lift too small to survive nearest rounding of their sum.
        self.x[0, 0, 0] = -(2.0**-48)
        self.x[0, 0, 1] = -(2.0**-110)
        s = audit(self.x, self.e)
        exact = (Fraction(1, 2**48) + Fraction(1, 2**110)) / (256 * 4)
        self.assertLess(Fraction.from_float(float(exact)), exact)
        self.assertEqual(s["contrasts"][0]["replicate_bound"], np.nextafter(float(exact), np.inf))

    def test_reject_unsafe_inputs_and_reductions(self):
        for bad in (
            self.x.astype(np.float32),
            self.x.transpose(0, 2, 1),
            self.x[1:],
            np.ma.array(self.x, mask=False),
            None,
        ):
            with self.assertRaises(ValueError):
                audit(bad, self.e)
        for bad in (self.e.astype(np.float32), self.e.T, np.ma.array(self.e), None):
            with self.assertRaises(ValueError):
                audit(self.x, bad)
        for x in (np.nan, np.inf, -np.inf):
            self.x[3, 6, 7] = x
            with self.assertRaises(ValueError):
                audit(self.x, self.e)
        self.x.fill(1.0)
        for err in (-1e-30, np.nan, np.inf, np.nextafter(5e-6, np.inf)):
            self.e[0, 0] = err
            with self.assertRaises(ValueError):
                audit(self.x, self.e)
        self.e.fill(0.0)
        self.x[0, 0, :] = np.finfo(np.float64).max
        with self.assertRaises(ValueError):
            audit(self.x, self.e)


if __name__ == "__main__":
    unittest.main()

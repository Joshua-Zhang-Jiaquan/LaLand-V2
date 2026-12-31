"""Generated tests for the identical-draw scope and length comparisons."""

import unittest

import numpy as np

import short_reader_262 as s


def plain():
    x = np.full((40, 2, 5, 256), 3, dtype=np.float64)
    c = [dict.fromkeys(s.COUNTS, 0) for _ in range(40)]
    return x, c, np.full((40, 2), 2.875, dtype=np.float64)


class TestEffects(unittest.TestCase):
    def test_no_length_effect(self):
        x, c, b = plain()
        x[:, 0, 3] = 2.0
        x[:, 0, 2] = 2.0
        x[:, 0, 4] = 2.0
        result = s.report(x, c, b)
        self.assertFalse(result["criteria"]["useful_beyond_131k"])
        self.assertFalse(result["criteria"]["all_five"])
        self.assertEqual(
            result["criteria"]["positive_lower_band"],
            ["native_long", "same_index", "local"],
        )
        m = result["outcomes"]["all"]["contrasts"]
        self.assertEqual(m["distance"]["tied"], 20)
        self.assertEqual(m["distance"]["removed"], 0)
        self.assertEqual(m["local"]["removed"], 3)
        self.assertAlmostEqual(m["local"]["without_largest"], 1)
        self.assertAlmostEqual(result["native"]["long"]["mean_cpu_minus_gpu"], 0.125)

    def test_slot_effects(self):
        x, c, b = plain()
        x[:, 0, 3] = 2.75
        x[:, 0, 3, ::32] = 2.25
        for j in range(40):
            c[j].update(
                changed_local=7,
                changed_buffer=4,
                changed_exchange=4,
                true_remote=3,
                any_remote=5,
            )
        z = s.report(x, c, b)
        self.assertTrue(z["criteria"]["all_five"])
        self.assertTrue(z["criteria"]["useful_beyond_131k"])
        self.assertEqual(z["counts"]["all"]["changed_buffer"], 160)
        self.assertEqual(z["counts"]["chinese"]["true_remote"], 60)
        for slot, value in (("all", 0.25 + 0.5 / 32), ("first", 0.75), ("later", 0.25)):
            out = z["outcomes"][slot]
            self.assertEqual(len(out["paths"]), 10)
            self.assertAlmostEqual(out["radius"], 0)
            for f in out["contrasts"].values():
                self.assertAlmostEqual(f["mean"], value)
                self.assertEqual(f["positive"], 20)

    def test_independent_pair_reconstruction(self):
        x, c, b = plain()
        a = np.arange(40) / 32
        x[:, 0, 3] += a[:, None]
        x[:, 0, 2] += 3 * a[:, None]
        x[:, 0, 4] -= a[:, None]
        left = s.report(x, c, b)["outcomes"]["all"]
        # Only one loss per reciprocal pair, even though there are two directions.
        pairs = (a[::2] + a[1::2]) / 2
        rng = np.random.default_rng(42)
        by_language = []
        for part in (pairs[:10], pairs[10:]):
            by_language.append(part[rng.integers(0, 10, size=(10000, 10))].mean(axis=1))
        both = (by_language[0] + by_language[1]) / 2
        delta = left["contrasts"]["distance"]
        np.testing.assert_allclose(
            delta["ci95"], np.quantile(2 * both, [0.025, 0.975]), atol=1e-12
        )
        np.testing.assert_allclose(
            left["radius"], np.quantile(abs(2 * both - 2 * pairs.mean()), 0.95)
        )
        self.assertAlmostEqual(delta["without_largest"], 2 * pairs[:-3].mean())
        self.assertAlmostEqual(delta["by_domain"]["english"], 2 * pairs[:10].mean())
        self.assertAlmostEqual(delta["by_domain"]["chinese"], 2 * pairs[10:].mean())
        self.assertAlmostEqual(
            left["contrasts"]["exchange"]["without_largest"], -2 * pairs.mean()
        )
        perm = np.arange(40).reshape(-1, 2)[:, ::-1].flatten()
        swapped = s.report(x[perm], c, b)["outcomes"]["all"]
        self.assertEqual(swapped, left)

    def test_reject_wrong_identity_or_mass(self):
        for problem in (
            "native",
            "pair",
            "anchor",
            "precision",
            "count",
            "nan",
            "negative",
        ):
            x, c, b = plain()
            if problem == "native":
                x[2, 0, 0, 0] += 1e-12
            if problem == "pair":
                x = x[:39]
            if problem == "anchor":
                b = b[:32]
            if problem == "precision":
                x = x.astype(np.float32)
            if problem == "count":
                c[2]["true_remote"] = 1
            if problem == "nan":
                x[-1, 0, 0, 0] = np.nan
            if problem == "negative":
                x[-1, 1, -1, -1] = -1.0
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                s.report(x, c, b)

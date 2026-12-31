import unittest
import numpy as np
import history_choice as c


class TestChoice(unittest.TestCase):
    @staticmethod
    def base(x):
        return np.full((36, 2, 8, 32), x, dtype=np.float64)

    def test_ties_and_future_mutation(self):
        s = self.base(2)
        f = self.base(2)
        d = self.base(2)
        f[:, :, 1:] = 0
        d[:, :, 1:] = 1
        x = c.rows(s, f, d)
        self.assertFalse(x["use_full"].any() or x["flips"].any())
        np.testing.assert_array_equal(x["selected"], 2.0)
        f[0, 0, 0, -1] = 1
        one = c.rows(s, f, d)
        f[0, 0, 1:] = 200
        two = c.rows(s, f, d)
        self.assertEqual(1, one["use_full"].sum())
        np.testing.assert_array_equal(one["use_full"], two["use_full"])
        self.assertLess(two["versus_short"][0, 0], 0)

    def test_sum_identity(self):
        x = np.random.default_rng(41).uniform(0.01, 4, (3, 36, 2, 8, 32))
        s, f, d = x
        z = c.rows(s, f, d)

        def full_view(long):
            score = s.copy()
            for i in range(36):
                for j in range(2):
                    if sum(long[i, j, 0]) < sum(s[i, j, 0]):
                        score[i, j, 1:] = long[i, j, 1:]
            return score

        pick = full_view(f)
        for k, v in dict(
            versus_short=s,
            versus_full=f,
            versus_blend=-np.log((np.exp(-f) + np.exp(-s)) * 0.5),
            exchange=full_view(d),
        ).items():
            np.testing.assert_allclose(z[k], (v - pick).mean((2, 3)), atol=1e-12)
        self.assertTrue(np.all(z["versus_short"] <= z["ceiling_vs_short"]))

    def test_sampling_uses_both_directions_and_recomputes_mix(self):
        x = np.random.default_rng(7).uniform(0.01, 4, (3, 36, 2, 8, 32))
        raw = c.rows(*x)
        seen = c.summarize(raw)["versus_frequency"]
        rng = np.random.default_rng(42)
        position = 0
        expected = np.zeros(10000)
        for n in (3, 33):
            indices = rng.integers(n, size=(10000, n)) + position

            def average(k):
                return raw[k][indices].mean((1, 2))

            expected += (
                (average("versus_short") - average("use_full") * average("later_gain"))
                * n
                / 36
            )
            position += n
        np.testing.assert_allclose(seen[3:], expected, atol=1e-12)

    def test_no_discrimination_and_constant_choices(self):
        s = self.base(1)
        f = self.base(2)
        f[:3] = 0.5
        stats = c.describe(c.summarize(c.rows(s, f, s)))
        self.assertAlmostEqual(stats["versus_frequency"]["mean"], 0, places=12)
        self.assertFalse(c.policy(stats)["older_content"])
        for k in ("versus_short", "versus_full", "versus_frequency", "exchange"):
            fake = {p: {"ci95": [0 if p == k else 1, 2]} for p in stats}
            self.assertFalse(c.policy(fake)["older_content"])

    def test_boundaries(self):
        y = self.base(1)
        with self.assertRaises(ValueError):
            c.choose(y, y)
        with self.assertRaises(ValueError):
            c.rows(y, y[1:], y)
        y[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            c.rows(y, y, y)

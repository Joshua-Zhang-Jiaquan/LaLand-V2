"""Exercise the exact streaming reader and a separate, unindexed oracle."""

import math, unittest
import numpy as np
from suffix_cache.analysis import panel
from suffix_cache.engine import (
    N,
    LN2,
    HORIZONS,
    census,
    collect,
    distribution,
    score,
    winners,
    mix,
)
from suffix_cache.oracle import audit


class Reading(unittest.TestCase):
    def test_tie(self):
        a = ((18, 14, 4), (13, 15, 8), (9, 15, 8), (8, 12, 8))
        self.assertEqual(winners(a), a[1:])
        self.assertEqual(dict(distribution(winners(a))), {15: 2 / 3, 12: 1 / 3})
        with self.assertRaises(ValueError):
            winners(a[::-1])

    def test_identity(self):
        seq = np.arange(4096, dtype=np.int64)
        base = np.arange(1, 257, dtype=np.float64) / 30
        rows = collect(seq)
        self.assertEqual(rows, [()] * 256)
        l, error = score(base, seq[-256:], rows)
        self.assertTrue(np.array_equal(l, np.broadcast_to(base, l.shape)))
        self.assertLess(error, 1e-11)

    def test_rational(self):
        # Visible two-to-one majority on the correct ID.
        base = np.full(256, np.log(5.0))
        rows = [((12, 3, 4), (11, 3, 4), (8, 5, 4))] * 2 + [()] * 254
        ids = [3, 5] + [6] * 254
        l, _ = score(base, ids, rows)
        p = 1 / 5
        q0 = (p + 2 / 3) / 2
        q1 = (p + 1 / 3) / 2
        self.assertAlmostEqual(math.exp(-l[2, 1]), (p * p + q0 * q1) / (p + q0), 14)
        self.assertAlmostEqual(l[2, 0], l[1, 0], 14)
        self.assertEqual(l[0, 2], base[2])
        self.assertTrue(np.allclose(np.exp(-l[0, :2]), [q0, q1]))

    def test_small_support_distribution(self):
        p = np.array([0.1, 0.4, 0.3, 0.2])
        a = np.array([0.0, 0.5, 0.5, 0.0])
        for prior in (-30.0, 0.0, 5.0, 60.0):
            y = [
                math.exp(mix(math.log(pi), math.log((pi + ai) / 2), prior))
                for pi, ai in zip(p, a, strict=True)
            ]
            self.assertAlmostEqual(sum(y), 1.0, 12)

    def test_extreme(self):
        seq = np.repeat(4, 4096)
        rows = collect(seq)
        b = np.full(N, 999.0, dtype=np.float64)
        l, e = score(b, seq[-N:], rows)
        self.assertTrue(np.isfinite(l).all())
        self.assertLessEqual(l[2].sum(), l[0].sum() + LN2 + 1e-9)
        self.assertLess(e, 1e-9)

    def test_real_widths(self):
        rng = np.random.default_rng(42)
        for width in HORIZONS:
            ids = rng.integers(10, size=width)
            ids[-256:-224] = ids[3:35]
            base = rng.uniform(0, 80, N)
            rows = collect(ids)
            l, e = score(base, ids[-N:], rows)
            check_rows, reference = audit(ids, base)
            self.assertEqual(rows, check_rows)
            np.testing.assert_allclose(l, reference, atol=1e-10, rtol=0)
            self.assertLess(e, 1e-9)
            ids[-11:] = 101
            edited = collect(ids)
            self.assertEqual(edited[:-10], rows[:-10])
            changed, _ = score(base, ids[-N:], edited)
            np.testing.assert_array_equal(l[:, :-11], changed[:, :-11])

    def test_postings_age(self):
        rows = [((49151, 22, 10), (35000, 3, 4)), ((49152, 7, 4),)] + [()] * 254
        r, hits = census(rows, 65536, [22, 7] + [3] * 254)
        self.assertEqual((r["older_used"], r["correct"], hits.sum()), (1, 2, 1))

    def test_pair_reduction(self):
        p = np.full((40, N), 2.0, dtype=np.float64)
        z = np.full((40, 4, 3, N), 1.9, dtype=np.float64)
        z[:, 2, 2] = 1.8
        hits = np.zeros_like(p, dtype=bool)
        hits[:, :128] = True
        s = panel(p, z, hits)
        self.assertEqual(s["sign"]["extreme"], 2)
        self.assertTrue(s["primary"] and s["iterative"] and s["beyond"])
        self.assertAlmostEqual(s["scores"]["length_elsewhere"]["mean"], 0.05, 13)
        z[:, 2, 2] = 1.95
        s = panel(p, z, hits)
        self.assertFalse(s["primary"] or s["iterative"] or s["beyond"])

    def test_inputs(self):
        with self.assertRaises(ValueError):
            collect(np.arange(2000, dtype=np.int64))
        with self.assertRaises(ValueError):
            score(np.zeros(N), [3] * N, [((5, 4, 3),)] * N)
        with self.assertRaises(ValueError):
            score(np.zeros(N - 1), [3] * N, [()] * N)

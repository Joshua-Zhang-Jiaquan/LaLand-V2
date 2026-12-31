"""Synthetic-only tests of the unindexed suffix-cache reference."""

from fractions import Fraction
from math import log
import unittest

import numpy as np

from suffix_cache.oracle import audit


class SuffixOracleTest(unittest.TestCase):
    def test_keep_recent_before_reranking_and_pool_ties(self):
        x = np.arange(4096) + 1000
        t = len(x) - 256
        records = ((20, 7, 16), (60, 7, 6), (100, 7, 10), (140, 8, 10), (180, 7, 10))
        for pos, token, length in records:
            x[pos - length:pos] = x[t - length:t]
            x[pos] = token
        x[t] = 7
        rows, loss = audit(x, np.full(256, log(5)))
        self.assertEqual(rows[0], records[:0:-1])
        q = (1 / 5 + 2 / 3) / 2
        mix = (1 / 5 + q) / 2
        np.testing.assert_allclose(np.exp(-loss[:, 0]), [q, mix, mix], atol=1e-15, rtol=0)

    def test_left_boundary_and_short_histories(self):
        x = np.arange(65536, dtype=np.uint32)
        t = len(x) - 256
        x[:5] = x[t - 4:t + 1]
        x[-1] = x[t - 5]  # No wrapping leftwards from the first key.
        donor = np.arange(len(x), dtype=np.uint32)
        donor[-16384:] = x[-16384:]
        base = np.linspace(0, 40, 256)
        self.assertEqual(audit(x, base)[0][0], ((4, int(x[4]), 4),))
        self.assertEqual(audit(donor, base)[0][0], ())
        for width in (4096, 16384):
            for data in (x, donor):
                rows, loss = audit(data[-width:], base)
                self.assertEqual(rows, [()] * 256)
                np.testing.assert_array_equal(loss, np.tile(base, (3, 1)))

    def test_overlap_cap_and_extreme_likelihoods(self):
        x = np.ones(4096, dtype=int)
        base = np.geomspace(1e-25, 1e4, 256)
        rows, loss = audit(x, base)
        self.assertEqual(rows[-1], tuple((len(x) - j, 1, 16) for j in range(2, 6)))
        self.assertTrue(np.isfinite(loss).all() and (loss >= 0).all())
        np.testing.assert_allclose(loss[:, 0] / base[0], [.5, .75, .75], rtol=1e-14)
        np.testing.assert_allclose(loss[:, -1], np.log([2, 4, 2]), rtol=1e-14)

    def test_posterior_by_exact_rational_joint_probabilities(self):
        x = np.random.default_rng(99).integers(4, size=4096)
        p = [Fraction(int(c) + 1, 10) for c in x[-256:]]
        base = np.array([-log(v) for v in p])
        rows, loss = audit(x, base)
        joint_p = joint_q = Fraction(1)
        for i, (row, prob) in enumerate(zip(rows, p)):
            q = prob
            if row:
                best = max(r[2] for r in row)
                top = [token for _, token, length in row if length == best]
                q = (prob + Fraction(top.count(x[i - 256]), len(top))) / 2
            mass = (joint_p * prob + joint_q * q) / (joint_p + joint_q)
            expected = [-log(v) for v in (q, (prob + q) / 2, mass)]
            np.testing.assert_allclose(loss[:, i], expected, atol=1e-14, rtol=0)
            joint_p *= prob
            joint_q *= q
        total = -log((joint_p + joint_q) / 2)
        self.assertAlmostEqual(loss[2].sum(), total, places=11)
        self.assertLessEqual(total, min(base.sum(), loss[0].sum()) + log(2) + 1e-12)

    def test_future_change_and_normalization(self):
        x = np.random.default_rng(123).integers(4, size=4096)
        base = -np.log((x[-256:] + 1) / 10)
        rows, loss = audit(x, base)
        k = 131
        self.assertTrue(rows[k])
        masses = []
        for alternative in range(4):
            y = x.copy()
            y[k - 256:] = alternative
            other, new = audit(y, -np.log((y[-256:] + 1) / 10))
            self.assertEqual(other[:k + 1], rows[:k + 1])
            np.testing.assert_array_equal(new[:, :k], loss[:, :k])
            masses.append(np.exp(-new[:, k]))
        np.testing.assert_allclose(np.sum(masses, axis=0), 1, atol=1e-14, rtol=0)

    def test_bad_inputs(self):
        x, b = np.zeros(4096, dtype=int), np.zeros(256)
        for seq, nll in ((x[1:], b), (x - 1, b), (x, b[:-1]), (x, b.astype(np.float32)),
                         (x, b - 1), (x, b + np.nan), (x, b + np.inf)):
            with self.assertRaises(ValueError):
                audit(seq, nll)

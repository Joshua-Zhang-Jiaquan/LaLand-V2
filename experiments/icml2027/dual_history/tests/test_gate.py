"""Generated histories and direct normalized neural distributions only."""

import math
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

from dual_history import State, crop, Reader
from suffix_cache.index import Index
from suffix_cache.oracle import _scan
from suffix_cache.engine import winners, distribution, score


def dense(m, prob):
    out = math.exp(m.neural) * prob
    for k, logp in m.extra:
        out[k] += math.exp(logp)
    return out


def expert(row, prob, odds):
    tied = distribution(winners(row))
    if not tied:
        return prob.copy(), prob.copy()
    q = prob / 2
    for k, p in tied:
        q[k] += p / 2
    return (prob + odds * q) / (1 + odds), q


class Checks(unittest.TestCase):
    def test_crop_boundary(self):
        row = ((26, 2, 6), (24, 7, 8), (23, 8, 9), (15, 7, 12))
        # The recent key remains complete. The strongest full match disappears.
        self.assertEqual(crop(row, 20), ((6, 2, 6), (4, 7, 4)))
        self.assertEqual(crop(row, 10), ((16, 2, 6), (14, 7, 8), (13, 8, 9), (5, 7, 5)))
        self.assertEqual(crop(row, 23), ())
        self.assertEqual(crop((), 20), ())

    def test_crop_against_direct_scan(self):
        rng = np.random.default_rng(4)
        for n in (1, 2, 3, 11):
            x = rng.integers(n, size=128)
            for stop in range(23, 129):
                full = _scan(x[:stop])
                for start in range(stop - 15):
                    self.assertEqual(crop(full, start), _scan(x[start:stop]))

    def test_normalized(self):
        prefix = [0, 1, 0, 1, 2, 0, 1, 0, 1, 0, 0, 1, 0, 1]
        row = _scan(np.array(prefix))
        p = np.array([0.2, 0.3, 0.5])
        for a, b in product((-6.0, 0.0, 3.0), repeat=2):
            gate = State(a, b).predict(row, 5)
            near, near_q = expert(crop(row, 5), p, math.exp(a))
            far, far_q = expert(row, p, math.exp(b))
            w = (1 + math.exp(b)) / (2 + math.exp(a) + math.exp(b))
            truth = near * (1 - w) + far * w
            np.testing.assert_allclose(dense(gate.dynamic, p), truth, rtol=1e-14)
            np.testing.assert_allclose(
                dense(gate.static, p), (near + far) / 2, rtol=1e-14
            )
            for k in range(len(p)):
                after, d, s = gate.observe(k, -math.log(p[k]))
                self.assertAlmostEqual(d, -math.log(truth[k]))
                self.assertAlmostEqual(s, -math.log((near[k] + far[k]) / 2))
                self.assertAlmostEqual(after.buffered, a + math.log(near_q[k] / p[k]))
                self.assertAlmostEqual(after.full, b + math.log(far_q[k] / p[k]))

    def test_single_query(self):
        counted = []

        def lookup(idx):
            counted.append(idx.position)
            return original(idx)

        original = Index.lookup
        with patch.object(Index, "lookup", lookup):
            m = Reader([1] * 25, 20, 5)
            for _ in range(5):
                prior = m.predict()
                self.assertIs(prior, m.predict())
                m.observe(1, 4.0)
        self.assertEqual(counted, list(range(25, 30)))
        with self.assertRaises(ValueError):
            m.predict()

    def test_prior_and_future(self):
        x = [1, 2, 3, 4, 5, 1, 2, 3, 4]
        p = Reader(x * 5, 14, 32)
        q = Reader(x * 5, 14, 32)
        for k in range(12):
            a, b = p.predict(), q.predict()
            self.assertEqual(a, b)
            if k == 0:
                self.assertEqual(a.dynamic, a.static)
            p.observe(1, 3.0)
            q.observe(1 if k < 11 else 2, 3.0)
        self.assertEqual(a, b)
        self.assertNotEqual(p.predict(), q.predict())

    def test_long_run(self):
        rng = np.random.default_rng(543)
        x = rng.integers(2, size=1024)
        base = rng.uniform(0.001, 10, size=256)
        run = Reader(x[:-256].tolist(), 520, 256)
        observations = []
        for k, lp in enumerate(base):
            run.predict()
            observations.append(run.observe(int(x[768 + k]), lp))
        seq, static = np.array(observations).T
        child = []
        for start in (520, 0):
            rows = [_scan(x[start : 768 + j]) for j in range(256)]
            results, _ = score(base, x[768:], rows)
            child.append(results[2])
        b, f = child
        self.assertAlmostEqual(
            seq.sum(), math.log(2) - np.logaddexp(-b.sum(), -f.sum()), places=10
        )
        np.testing.assert_allclose(
            static, math.log(2) - np.logaddexp(-b, -f), atol=2e-13, rtol=0
        )
        self.assertLessEqual(seq.sum(), min(b.sum(), f.sum()) + math.log(2) + 1e-10)

    def test_scores_in_log_space(self):
        pred = State(1000.0, -1000.0).predict(((16, 3, 16),), 15)
        self.assertEqual(pred.dynamic.loss(2, 1300.0), 1300.0)
        self.assertAlmostEqual(pred.dynamic.loss(3, 1300.0), 1300.0)
        self.assertAlmostEqual(pred.static.loss(3, 1300.0), 1000.0 + 2 * math.log(2))
        after, _, _ = pred.observe(3, 1300.0)
        self.assertEqual(after.buffered, 1000.0)
        self.assertAlmostEqual(after.full, 300.0 - math.log(2))

    def test_errors(self):
        with self.assertRaises(ValueError):
            State(math.nan, 1.0)
        with self.assertRaises(ValueError):
            crop(((14, 1, 16),), 0)
        with self.assertRaises(ValueError):
            crop(((12, 0, 7), (14, 1, 11)), 0)
        with self.assertRaises(ValueError):
            Reader([1] * 19, -1, 12)
        r = Reader([2] * 16, 2, 1)
        with self.assertRaises(ValueError):
            r.observe(1, 1.0)
        a = r.predict()
        with self.assertRaises(ValueError):
            r.observe(1, float("nan"))
        self.assertIs(r.predict(), a)
        r.observe(1, 2.0)
        with self.assertRaises(ValueError):
            r.observe(1, 2.0)

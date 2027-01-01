"""Generated mixture, floor and streaming tests with no checkpoints or text."""

import math
from itertools import product
import unittest
import numpy as np

from mass_floor.reader import (
    State,
    RULES,
    CAP,
    Reader,
    deficit,
    fraction,
    unbounded,
    Probability,
)


def dense(q, p):
    out = math.exp(q.neural) * p
    for i, v in q.extra:
        out[i] += math.exp(v)
    return out


class FloorTests(unittest.TestCase):
    def test_normalization_and_certificate(self):
        p = np.array([0.1, 0.4, 0.2, 0.05, 0.15, 0.1])
        for a, b, s, row in product(
            (-82.0, -1.0, 0.0, 2.0, 80.0),
            (-2.0, 0.0, 4.0),
            (0.0, CAP / 2, CAP),
            (
                (),
                ((8, 2, 8),),
                ((80, 1, 6), (73, 2, 6), (18, 1, 8), (10, 3, 8)),
                ((80, 1, 6), (73, 1, 6), (18, 1, 6), (10, 3, 6)),
                ((39, 0, 10), (23, 3, 10), (11, 3, 10)),
                ((80, 1, 6), (18, 1, 6), (10, 1, 6)),
            ),
        ):
            f = State(a, b, math.log(math.expm1(s)) if s else float("-inf")).predict(
                row, 32
            )
            B = dense(f.buffered, p)
            F = dense(f.full, p)
            M = dense(f, p)
            self.assertAlmostEqual(float(M.sum()), 1.0)
            self.assertLessEqual(len(f.extra), 4)
            self.assertTrue(np.all(F >= (1 - f.gap) * B - 1e-14))
            self.assertTrue(np.all(M >= (1 + math.exp(-s)) * 0.5 * B - 1e-14))
            np.testing.assert_allclose(
                M, (1 - f.alpha) * B + f.alpha * F, rtol=1e-13, atol=1e-15
            )
            for k in range(len(p)):
                updated, value, local, remote = f.observe(k, float(-math.log(p[k])))
                self.assertAlmostEqual(value, -math.log(M[k]))
                self.assertAlmostEqual(local, -math.log(B[k]))
                self.assertAlmostEqual(remote, -math.log(F[k]))
                self.assertLessEqual(value - local, s - updated.allowance + 2e-12)
        self.assertEqual(fraction(0.02, CAP, "proposal"), 1.0)
        self.assertEqual(fraction(1.0, CAP, "proposal"), fraction(0.0, CAP, "half"))
        self.assertAlmostEqual(
            deficit(Probability(), Probability().mix(((2, 1.0),), 0.0)), 0.25
        )

    def test_unbounded_child_update(self):
        state = State()
        odds = math.expm1(CAP)
        for token in (0, 1, 2, 1, 1, 2, 4, 5):
            q = state.predict(((63, 0, 4), (24, 2, 8), (18, 1, 8)), 40)
            old = unbounded(q)
            p = np.array([0.15, 0.2, 0.3, 0.1, 0.15, 0.1])
            b, f = dense(q.buffered, p), dense(q.full, p)
            np.testing.assert_allclose(
                dense(old, p), (b + odds * f) / (1 + odds), atol=5e-15
            )
            base = -math.log(p[token])
            state, _, _, _ = q.observe(token, base)
            odds *= f[token] / b[token]

    def test_repeated_misses_and_surprise(self):
        for rule in RULES:
            s = State()
            costs = []
            for i in range(256):
                q = s.predict(((80, 1, 4), (16, 2, 9)), 40, rule)
                token = 2 if i in (75, 183) else 1
                s, m, b, _ = q.observe(token, 500.0 if token == 2 else 1.0)
                self.assertGreater(s.allowance, 0.0)
                costs.append(m - b)
            prefix = np.cumsum([0, *costs])
            self.assertLessEqual(
                (prefix - np.minimum.accumulate(prefix)).max(), CAP + 1e-10
            )
            for token in (1, 2, 5):
                q = s.predict(((80, 1, 4), (16, 2, 9)), 40, rule)
                result = q.observe(token, 1e160)
                self.assertTrue(all(math.isfinite(x) for x in result[1:]))

    def test_cap_control_preserves_surprise(self):
        row = ((80, 1, 4), (16, 2, 9))
        first = State().predict(row, 40, "cap")
        s, *_ = first.observe(1, 500.0)
        self.assertTrue(0 < s.allowance < 1e-200)
        s, m, b, _ = s.predict(row, 40, "cap").observe(2, 500.0)
        self.assertGreater(s.allowance, 0.01)
        self.assertGreater(b - m, 0.01)
        self.assertLessEqual(s.allowance, CAP)
        s = State()
        for token in (1, 1, 1):
            s, *_ = s.predict(row, 40, "cap").observe(token, 500.0)
        self.assertLess(s.logit, -1000)
        for token in (2, 2, 2, 2):
            s, *_ = s.predict(row, 40, "cap").observe(token, 500.0)
        self.assertGreater(s.allowance, 0.1)

    def test_no_future_or_duplicate_advance(self):
        prefix = list(range(16)) * 2 + [33, 34] + list(range(8))
        x, y = [Reader(prefix, 30, 2) for _ in range(2)]
        a = x.predict()
        self.assertIs(a, x.predict())
        self.assertTrue(a.admitted)
        self.assertEqual(a, y.predict())
        with self.assertRaises(ValueError):
            x.observe(1, float("nan"))
        self.assertEqual(x.index.position, len(prefix))
        for obj, tok in [(x, 8), (y, 52)]:
            obj.observe(tok, 6.0)
            with self.assertRaises(ValueError):
                obj.observe(1, 1.0)
        self.assertNotEqual(x.state, y.state)
        x.predict()
        x.observe(7, 4.0)
        with self.assertRaises(ValueError):
            x.predict()

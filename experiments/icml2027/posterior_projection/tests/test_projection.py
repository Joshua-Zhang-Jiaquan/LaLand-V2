"""Test the projection without examples, models or scheduler access."""

from itertools import product
from math import exp, expm1, fsum, log
from random import Random
from unittest import TestCase

from posterior_projection.reader import CAP, STOP, Probability, Reader, project


def vector(weights):
    x = [v / fsum(weights) for v in weights]
    return Probability(log(x[0]), tuple((i, log(v)) for i, v in enumerate(x[1:]) if v))


def dense(p, n):
    return [exp(p.neural)] + [
        exp(dict(p.extra).get(i, -float("inf"))) for i in range(n - 1)
    ]


def exhaustive(b, u, s):
    """Enumerate free faces using linear probabilities, select highest log score."""
    lower = [v * (1 + exp(-s)) / 2 for v in b]
    feasible = []
    for free in product([True, False], repeat=len(b)):
        denom = fsum(v for v, use in zip(u, free) if use)
        if not denom:
            continue
        scale = (1 - fsum(v for v, use in zip(lower, free) if not use)) / denom
        p = [scale * v if use else lo for v, use, lo in zip(u, free, lower)]
        if any(x < lo - 1e-14 or (y and x <= 0) for x, lo, y in zip(p, lower, u)):
            continue
        feasible.append((fsum(v * log(x) for v, x in zip(u, p) if v), p))
    return max(feasible)


class Projection(TestCase):
    def test_enumerated_active_sets(self):
        rng = Random(42)
        for n in range(2, 6):
            for _ in range(100):
                b, u = [
                    vector(
                        [rng.random() + 0.01]
                        + [
                            rng.random() if rng.choice([1, 1, 0]) else 0
                            for _ in range(n - 1)
                        ]
                    )
                    for _ in range(2)
                ]
                s = rng.uniform(0.001, CAP)
                b0, u0 = dense(b, n), dense(u, n)
                best, expected = exhaustive(b0, u0, s)
                actual, count = project(b, u, s)
                m = dense(actual, n)
                self.assertLessEqual(count, n - 1)
                self.assertLess(max(abs(x - y) for x, y in zip(expected, m)), 5e-13)
                self.assertAlmostEqual(fsum(m), 1.0, places=13)
                self.assertTrue(
                    all(x >= (1 + exp(-s)) / 2 * y - 1e-14 for x, y in zip(m, b0))
                )
                line = dense(project(b, u, s, line=True)[0], n)
                self.assertGreaterEqual(
                    best + 2e-13, fsum(v * log(w) for v, w in zip(u0, line) if v)
                )

    def test_feasible_and_clamped(self):
        b = vector([7, 3])
        u = vector([0.7 - 1e-14, 0.3 + 1e-14])
        self.assertEqual(project(b, u, CAP), (u, 0))
        self.assertEqual(project(b, u, STOP), (b, 0))
        self.assertEqual(project(b, b, CAP), (b, 0))
        # A high-probability local successor can need protection while an
        # unrelated successor still warrants mass from the neural component.
        b, u = vector([0.75, 0.25, 0]), vector([0.61, 0.03, 0.36])
        m, clips = project(b, u, CAP)
        l, _ = project(b, u, CAP, line=True)
        self.assertTrue(clips)
        self.assertGreater(dense(m, 3)[2], dense(l, 3)[2])
        # A target lacking the near point mass exercises an exact zero.
        m, clipped = project(b, Probability(), CAP)
        self.assertEqual(clipped, 1)
        self.assertAlmostEqual(dense(m, 3)[1], 0.25 * (1 + exp(-CAP)) / 2)

    def test_numeric_limits(self):
        b = vector([1, 1])
        u = Probability(0.0, ((2, -1300.0),))
        for s in (CAP, 1e-10, 1.01 * STOP):
            m, _ = project(b, u, s)
            self.assertAlmostEqual(exp(dict(m.extra)[0]), 0.5 + 0.25 * expm1(-s))
            self.assertLess(m.loss(2, 1500.0), 1301.0)
            self.assertEqual(m.loss(1, 0.0), -m.neural)

    def test_duplicate_successors_and_unchanged_forecasts(self):
        row = ((100, 2, 4), (90, 2, 4), (70, 3, 4), (20, 9, 6))
        state = Reader()
        first = state.predict(row, 50)
        self.assertEqual(first.child.local, ((2, 2 / 3), (3, 1 / 3)))
        self.assertEqual(state.predict(row, 50), first)
        left, _ = first.observe(2, 5.0)
        right, _ = first.observe(9, 5.0)
        self.assertNotEqual(left.predict(row, 50), right.predict(row, 50))
        self.assertEqual(state.predict(row, 50), first)

    def test_every_span_and_line_saturation(self):
        rng = Random(16)
        for mode in (False, True):
            r = Reader(line=mode)
            regret = [0.0]
            for _ in range(256):
                y = rng.randrange(6)
                base = -log(rng.random() / 6)
                row = tuple(
                    (p, rng.randrange(5), rng.randint(4, 8)) for p in (140, 120, 60, 25)
                )
                f = r.predict(row, 80)
                r, loss = f.observe(y, base)
                regret.append(regret[-1] + loss - f.child.buffered.loss(y, base))
                self.assertGreaterEqual(r.allowance, 0.0)
                if mode and f.constraints:
                    b, m = dense(f.child.buffered, 6), dense(f.distribution, 6)
                    self.assertAlmostEqual(
                        min(v / x for x, v in zip(b, m) if x),
                        (1 + exp(-f.prior.allowance)) / 2,
                        places=11,
                    )
            self.assertLessEqual(
                max(y - x for i, x in enumerate(regret) for y in regret[i:]),
                CAP + 1e-10,
            )
            q = Reader(allowance=STOP, line=mode).predict(((22, 1, 9),), 20)
            self.assertEqual(q.distribution, q.child.buffered)
            self.assertEqual(q.observe(1, 4.0)[0].allowance, STOP)

    def test_malformed(self):
        for b in (
            Probability(-0.5),
            Probability(0, ((0, -89.0), (0, -89.0))),
            Probability(float("nan")),
        ):
            with self.assertRaises(ValueError):
                project(b, Probability(), CAP)
        for s in (-0.1, CAP + 1e-10, float("nan"), True):
            with self.assertRaises(ValueError):
                project(Probability(), Probability(), s)
        with self.assertRaises(ValueError):
            project(vector([1, 1, 1, 1, 1]), vector([1, 0, 0, 0, 0, 1]), CAP)

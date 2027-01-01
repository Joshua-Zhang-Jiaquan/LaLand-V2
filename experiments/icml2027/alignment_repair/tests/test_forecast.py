"""Generated prefixes, no index files or model."""

from array import array
from itertools import product
from math import exp, fsum, isfinite, log
from unittest import TestCase

from alignment_repair import CUT, LIMIT_NLL, START, State
from alignment_repair.reference import reference


class ForecastTest(TestCase):
    def setUp(self):
        self.x = array("I", [0]) * CUT
        self.x[9:15] = array("I", [1, 2, 3, 4, 5, 6])
        self.row = ((9, 1, 4),)

    def arm(self, mode="adaptive"):
        f = State(mode).predict(self.row, self.x)
        self.assertEqual((f.base, f.log_atoms), (1, ()))
        return f.observe(7, 1.)[1]

    def test_update_and_expiry(self):
        a, u = self.arm(), self.arm("uniform")
        prior = a.predict((), self.x)
        self.assertEqual(prior.log_atoms, u.predict((), self.x).log_atoms)
        for i in range(4):
            fa, fu = a.predict((), self.x), u.predict((), self.x)
            self.assertEqual(fa.votes, (1+i, 2+i, 3+i))
            self.assertAlmostEqual(fa.base + fsum(exp(v) for _, v in fa.log_atoms), 1)
            self.assertEqual(fa.log_atoms == fu.log_atoms, i == 0)
            la, a = fa.observe(2+i, 8.)
            lu, u = fu.observe(2+i, 8.)
            self.assertEqual(la < lu, i > 0)
        self.assertEqual(a.predict((), self.x).base, 1.)
        self.assertFalse(a.starts or u.starts)
        self.assertEqual(prior, self.arm().predict((), self.x))

    def test_hit_cancels_and_can_rearm(self):
        state = self.arm()
        for y, armed in ((2, False), (5, True)):
            f = state.predict(((10, 2, 5),), self.x)
            loss, new = f.observe(y, 2.)
            self.assertEqual(loss, 2.)
            self.assertEqual(new.starts, (10, 11, 12) if armed else ())
        # Any tied winner can veto, even a local ID. Nonwinners cannot veto.
        for length, active in ((4, True), (5, False), (6, False)):
            row = ((START-7, 3, length), (9, 1, 5))
            _, new = state.predict(row, self.x).observe(3, 2.)
            self.assertEqual(bool(new.starts), active)

    def test_duplicates_and_boundary(self):
        row = tuple((p, 0, 4) for p in (30, 29, 26, 21))
        f = State().predict(row, self.x).observe(9, 1.)[1].predict((), self.x)
        self.assertEqual((len(f.votes), len(f.log_atoms)), (12, 1))
        self.assertAlmostEqual(exp(f.log_atoms[0][1]), 1/32)
        for p in (CUT-6, CUT-5):
            _, new = State().predict(((p, 0, 4),), self.x).observe(1, 0.)
            self.assertEqual(bool(new.starts), p == CUT-6)

    def test_extreme_base_survives_a_reversal(self):
        f = self.arm().predict((), self.x)
        loss, state = f.observe(1, 10000.)
        self.assertAlmostEqual(loss, log(96))
        f = state.predict((), self.x)
        nll, _ = f.observe(4, 20000.)
        self.assertTrue(isfinite(nll) and 9900 < nll < 10100)
        self.assertAlmostEqual(f.observe(101, 15.)[0] - 15., LIMIT_NLL)

    def test_small_exhaustive_path_products(self):
        rows = [self.row] + [()] * 255
        base = [2.] * 256
        for continuation in product((1, 3, 5, 7), repeat=4):
            y = (9, *continuation) + (0,) * 251
            direct = reference(y, base, rows, self.x)
            for path, expected in zip(("adaptive", "uniform"), direct):
                state = self.arm(path)
                for j, token in enumerate(continuation, 1):
                    nll, state = state.predict((), self.x).observe(token, 2.)
                    self.assertAlmostEqual(nll, expected[j], places=12)

    def test_rejections(self):
        for row in (((START, 2, 4),), ((8, 1, 4),), ((9, 1, 4),)*2,
                    ((9, 1, 3),), ((9, 1, 11),)):
            with self.assertRaises(ValueError):
                State().predict(row, self.x)
        with self.assertRaises(ValueError):
            State().predict((), self.x[:-1])
        with self.assertRaises(ValueError):
            State(step=256).predict((), self.x)
        f = self.arm().predict((), self.x)
        for y, base in ((1, True), (1, float("nan")), (1, -1.), (True, 1.), (248070, 1.)):
            with self.assertRaises(ValueError):
                f.observe(y, base)

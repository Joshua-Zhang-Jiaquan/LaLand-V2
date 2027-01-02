"""Generated causal forecasts and independent products. No numerical dependencies."""

from itertools import product
from math import exp, fsum, isfinite, log
from unittest import TestCase

from backoff_state import EMPTY, PRIOR, START, State
from backoff_state.reference import losses

SHORT = (((13, 1), (12, 0), (11, 0)), ((12, 0), (10, 1)), ())
EXACT = ((9, 3, 5),)


class Kernel(TestCase):
    def test_support_prior_and_update(self):
        a, f = State(), State("fixed")
        p = a.predict((), SHORT)
        weights = {k: exp(v) for k, v in p.log_atoms}
        self.assertAlmostEqual(weights[0], (2/3+1/2)/192)
        self.assertAlmostEqual(weights[1], (1/3+1/2)/192)
        self.assertAlmostEqual(p.base + sum(weights.values()), 1)
        self.assertAlmostEqual(p.base, 1-2/192)
        x, a = p.observe(0, 6.)
        y, f = f.predict((), SHORT).observe(0, 6.)
        self.assertEqual(x, y)
        self.assertEqual(f.logits, PRIOR)
        self.assertNotEqual(a.logits, PRIOR)
        self.assertGreater(a.logits[1], a.logits[2])
        self.assertAlmostEqual(a.logits[0] - a.logits[3], log(3))
        self.assertLess(a.predict((), SHORT).observe(0, 6.)[0], x)
        # Duplicates receive their own votes and retain an empirical frequency.
        self.assertEqual(p.channels[0], ((0, 2/3), (1, 1/3)))

    def test_prefix_excess_and_decimal(self):
        groups = [SHORT, EMPTY, ((), (), ((9, 1),)), SHORT]
        for y in product(range(3), repeat=4):
            base = (5., 6., 9., 3.)
            expected = losses(base, y, groups)
            for mode, direct in zip(("adaptive", "fixed"), expected):
                state = State(mode)
                excess = 0.
                for k, rows in enumerate(groups):
                    f = state.predict(EXACT if k == 1 else (), rows)
                    self.assertAlmostEqual(f.base + fsum(exp(q) for _, q in f.log_atoms), 1.)
                    observed, state = f.observe(y[k], base[k])
                    self.assertAlmostEqual(observed, direct[k], places=12)
                    excess += observed-base[k]
                    if mode == "adaptive":
                        self.assertLessEqual(excess, log(2)+1e-12)

    def test_full_suffix_and_inert_slots(self):
        active = tuple(((9, 0),) for _ in range(3))
        state = State()
        total = 0.
        for i in range(256):
            old = state.logits
            gate = EXACT if i in (31, 32) else ()
            miss = i == 39
            p = state.predict(gate, EMPTY if gate or miss else active)
            loss, state = p.observe(1, 4.)
            if gate or miss:
                self.assertEqual((loss, state.logits), (4., old))
            total += loss - 4.
        self.assertTrue(.69 < total < log(2))
        with self.assertRaises(ValueError):
            state.predict(())

    def test_bad_boundaries_and_extremes(self):
        with self.assertRaises(ValueError):
            State().predict(EXACT, SHORT)
        for row in (((START, 1),), ((2, 1),), ((5, 1), (5, 1)), ((8, 248070),)):
            with self.assertRaises(ValueError):
                State().predict((), ((), (), row))
        f = State().predict((), SHORT)
        for y, value in ((False, 0.), (2, True), (2, float("inf")), (2, -1.)):
            with self.assertRaises(ValueError):
                f.observe(y, value)
        score, state = f.observe(0, 10000.)
        self.assertTrue(isfinite(score) and score < 6)
        rare = state.predict((), ((), (), ((9, 1),)))
        self.assertLess(rare.observe(1, 20000.)[0], 11000.)

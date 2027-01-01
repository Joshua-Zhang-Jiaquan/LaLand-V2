from dataclasses import FrozenInstanceError, replace
from math import exp, fsum, isfinite, log
from random import Random
from unittest import TestCase

from dual_history import crop
from horizon_posterior import NAMES, STARTS, State
from suffix_cache.engine import score
from suffix_cache.index import Index


class Horizon(TestCase):
    def test_child_parity_and_bounds(self):
        rng = Random(42)
        bases = [rng.random()*10 for _ in range(256)]
        observed = [rng.randrange(3) for _ in bases]
        rows, results = [], []
        s = State()
        for i, (token, b) in enumerate(zip(observed, bases)):
            positions = [524031 + i, 520192 + i%20, 258048 + i%18, 17]
            rows.append(tuple((p, rng.randrange(3), rng.randrange(4, 17))
                              for p in positions[:i%5]))
            s, losses = s.predict(rows[-1]).observe(token, b)
            results.append(losses)
        self.assertEqual(NAMES, ("local", "buffer", "full", "equal", "global", "conditional", "final"))
        totals = tuple(map(fsum, zip(*results)))
        for j, start in enumerate(STARTS):
            expected, _ = score(bases, observed, [crop(row, start) for row in rows])
            for i, loss in enumerate(expected[2]):
                self.assertAlmostEqual(results[i][j], loss, places=11)
        self.assertLessEqual(totals[-1], min(totals[:3]) + log(6) + 1e-10)
        for n in (12, 4):
            self.assertLessEqual(totals[-1], fsum(bases) + log(n) + 1e-10)
        with self.assertRaises(ValueError):
            s.predict(())

    def test_crop_rebase_duplicates_and_crossing(self):
        row = ((520196, 3, 12), (520195, 4, 16), (258052, 3, 16), (258051, 7, 16))
        p = State().predict(row)
        self.assertEqual(p.votes, (((3, 1.),), ((4, 1.),), ((4, 1/3), (3, 1/3), (7, 1/3))))
        rebased = tuple((pos + 258048, y, n) for pos, y, n in crop(row, 258048))
        self.assertEqual(rebased[-1], (258052, 3, 4))
        s = State()
        for t in (3, 4, 7, 4):
            pred = s.predict(rebased)
            self.assertEqual(pred.mixtures[1], pred.mixtures[2])
            s, losses = pred.observe(t, 5.)
            self.assertEqual(losses[1], losses[2])
        # Duplicate winning IDs retain frequency; a shorter match is ignored.
        dup = ((21, 3, 8), (20, 3, 8), (19, 4, 8), (18, 2, 7))
        self.assertEqual(State().predict(dup).votes[-1], ((3, 2/3), (4, 1/3)))

    def test_miss_and_causality(self):
        start = State()
        q = start.predict(((20, 3, 12),))
        a, _ = q.observe(3, 3.)
        b, _ = q.observe(1, 3.)
        self.assertNotEqual(a, b)
        self.assertEqual(start.predict(((20, 3, 12),)), q)
        self.assertEqual(a.bins[2], a.global_weights)
        self.assertEqual(a.bins[:2] + a.bins[3:], start.bins[:2] + start.bins[3:])
        self.assertEqual(a.odds[:2], (0., 0.))
        c, losses = a.predict(()).observe(4, 17.)
        self.assertEqual(c, replace(a, count=2))
        self.assertEqual(losses, (17.,)*7)
        with self.assertRaises(FrozenInstanceError):
            start.count = 2

    def test_finite_extremes(self):
        s = State()
        s, _ = s.predict(((30, 0, 7),)).observe(1, 1e250)
        self.assertAlmostEqual(s.global_weights[2], log(.75))
        for t in range(255):
            row = ((524030, 0, 8), (14, 1, 12))
            p = s.predict(row)
            s, losses = p.observe(t % 3, (1e250, 1e4, 0.)[t % 3])
            self.assertTrue(all(isfinite(v) and v >= 0 for v in losses))
            for m in p.mixtures:
                self.assertAlmostEqual(exp(m.neural) + sum(exp(v) for _, v in m.extra), 1.)

    def test_no_interior_bound(self):
        s = State()
        for _ in range(10):
            s, _ = s.predict(((70, 0, 12),)).observe(0, 20.)
        _, losses = s.predict(((520250, 1, 8), (420000, 0, 12))).observe(1, 20.)
        self.assertGreater(losses[-1] - min(losses[:3]), log(6))

    def test_actual_visible_index(self):
        index = Index(512)
        for i in range(64):
            index.append(i%3)
        s = State()
        for i in range(256):
            row = tuple((p + 524032 - 64, y, n) for p, y, n in index.lookup())
            p = s.predict(row)
            self.assertEqual(len(set(p.mixtures)), 1)
            t = (i + 64) % 3
            s, _ = p.observe(t, 4.)
            index.append(t)

    def test_invalid(self):
        for row in ([], ((524032, 1, 4),), ((4, 1, 5),), ((4, 1, 4),)*2, ((9, -1, 4),),
                    ((26, 0, 17),), ((7, True, 4),), ((9, 2, 4.),), ((11, 3),),
                    tuple((n, 0, 4) for n in range(10, 5, -1))):
            with self.assertRaises(ValueError):
                State().predict(row)
        for y, v in ((1, float("nan")), (True, 0.), (1, -1.), (-1, 2), (1, True)):
            with self.assertRaises(ValueError):
                State().predict(()).observe(y, v)
        with self.assertRaises(ValueError):
            State(global_weights=(0., 0., float("inf")))

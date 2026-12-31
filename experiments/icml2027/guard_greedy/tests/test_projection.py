"""Generated emissions, synthetic ties and an independently evolving dense oracle."""

import math
import unittest

import numpy as np

from dual_greedy import Emission
from history_guard import Prediction

from guard_greedy import Session, Projection
from guard_greedy.diagnostic import Dense


class Toy:
    vocab = 12

    def __init__(self):
        self.seen = []
        self.calls = 0

    @property
    def position(self):
        return len(self.seen)

    def append(self, k):
        self.seen.append(k)

    def emit(self):
        self.calls += 1
        x = np.sin(1.17 * np.arange(self.vocab) + sum(self.seen[-12:]) + 0.3 * self.position)
        # ID zero occurs twice plus one masked padding slot. Gate and pointer
        # simplexes each carry deliberate finite normalization residuals.
        ptr = np.log([1, 0.1, 0.2, 0.3, 0.4]) + 4e-6
        return Emission(
            x.astype("f4"),
            (0, 0, 0, 8, self.seen[-1]),
            (False, True, True, True, True),
            tuple(ptr),
            math.log(0.7) + 2e-6,
            math.log(0.3) - 1e-6,
        )


class Checks(unittest.TestCase):
    def test_all_probabilities_prefixes_and_replay(self):
        prefix = [9, 1, 2, 3, 4, 8, 7, 1, 2, 3, 4, 6, 9, 1, 2, 3, 4]
        source = Toy()
        session = Session(source, prefix, start=6)
        oracle = Dense(prefix, 6)
        alternate = Toy()
        alternate.seen.extend(prefix)
        items = []
        for i in range(256):
            e = alternate.emit()
            ref = oracle.predict(e)
            pred = session.guard.predict()
            projection = Projection(e, source.vocab, pred)
            self.assertTrue(np.shares_memory(projection.neural.x, e.logits))
            np.testing.assert_allclose(ref.sum(1), 1, atol=1e-13, rtol=0)
            got = np.array([projection.scores(k) for k in range(source.vocab)]).T
            np.testing.assert_allclose(got, -np.log(ref), atol=1e-11, rtol=0)
            greedy = int(ref[1].argmax())
            y = [8, 7, 1, 2, 3, 4, 6, 9, 1, 2, 3, 4][i % 12] if i < 85 else greedy
            s = next(session.teacher_forced([y])) if i < 85 else next(session.generate(1))
            self.assertEqual((s.greedy, s.id, s.position), (greedy, y, len(oracle.seen)))
            np.testing.assert_allclose(s.nll, -np.log(ref[:, y]), atol=1e-11, rtol=0)
            items.append(s)
            oracle.observe(y)
            alternate.append(y)
        self.assertTrue(items[0].admitted)
        self.assertEqual(source.seen, oracle.seen)
        self.assertEqual(source.calls, 256)
        self.assertEqual(session.guard.remaining, 0)
        for iterator in (session.generate(1), session.teacher_forced([2])):
            with self.assertRaises(ValueError):
                next(iterator)
        self.assertEqual(source.calls, 256)
        # A fresh recipient resets the prior and the visible histories.
        fresh = Session(Toy(), prefix, start=6)
        self.assertEqual(list(fresh.teacher_forced([s.id for s in items])), items)

    def test_sparse_support_ties_and_full_size_logits(self):
        size = 248070
        x = np.zeros(size, dtype=np.float32)
        x.flags.writeable = False
        e = Emission(
            x,
            tuple(range(1, 33)),
            (True,) * 32,
            (-math.log(32),) * 32,
            math.log(0.6),
            math.log(0.4),
        )
        p = Prediction(-math.log(2), tuple((i, -math.log(8)) for i in (36, 35, 34, 33)), True)
        proj = Projection(e, size, p)
        self.assertIs(proj.neural.x, x)
        self.assertEqual(len(proj.candidates), 37)
        self.assertEqual(proj.greedy(), 33)
        blank = Prediction(0.0, (), False)
        self.assertEqual(Projection(e, size, blank).greedy(), 1)
        none = Emission(np.zeros(5), (), (), (), 0.0, -math.inf)
        self.assertEqual(Projection(none, 5, blank).greedy(), 0)

    def test_log_space_and_normalization(self):
        no_cache = Prediction(0.0, (), False)
        e = Emission(np.array([1e20, 1e20, -1e20]), (2,), (True,), (0.0,), -10000, 0.0)
        proj = Projection(e, 3, no_cache)
        self.assertEqual(proj.greedy(), 2)
        self.assertAlmostEqual(proj.scores(0).guarded, 10000 + math.log(2))
        for p in (
            Prediction(0.0, ((1, -1.0),), True),
            Prediction(-math.log(2), ((1, -math.log(4)), (1, -math.log(4))), False),
            Prediction(-math.log(2), ((3, -math.log(2)),), False),
        ):
            with self.assertRaises(ValueError):
                Projection(e, 3, p)

    def test_observe_only_after_selection_and_reject_overflow(self):
        prefix = [7, 1, 2, 3, 4, 5, 1, 2, 3, 4]
        s = Session(Toy(), prefix, start=3, targets=2)
        with self.assertRaises(ValueError):
            list(s.generate(3))
        with self.assertRaises(ValueError):
            list(s.teacher_forced([-1]))
        self.assertEqual(s.reader.calls, 0)
        x = list(s.teacher_forced([0, 8]))
        y = list(Session(Toy(), prefix, start=3, targets=2).teacher_forced([1, 7]))
        self.assertEqual(x[0].greedy, y[0].greedy)
        self.assertNotEqual(x[0].nll, y[0].nll)
        for targets in (257, 0, True):
            with self.assertRaises(ValueError):
                Session(Toy(), prefix, start=3, targets=targets)
        with self.assertRaises(ValueError):
            Session(s.reader, prefix, start=3)

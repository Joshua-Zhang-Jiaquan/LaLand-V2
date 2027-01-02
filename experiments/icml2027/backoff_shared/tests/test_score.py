"""Generated histories and a fake read-only historical replay."""
from hashlib import sha256
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import math
import numpy as np

from backoff_shared import ARMS, run, score as s
from copy_path import Reader


def sample():
    ids = np.arange(4096)
    ids[3836:3840] = [9999, 103, 104, 105]  # miss, then three available lengths
    ids[3840:3850] = np.arange(106, 116)
    ids[3860:] = np.resize(np.array([13, 13, 12, 7, 8, 9, 10]), 236)
    return ids


def grade(*args):
    pass


def frozen(*, step, boundaries, receipts):
    if (step, boundaries, receipts) != (11778, list(ARMS), list(ARMS)):
        raise ValueError("bad order")
    result = dict(readers={k: dict(header=dict(boundary=k), receipt=k) for k in ARMS})
    for i in range(5):
        grade([], np.arange(5), dict(native=i), np.ones(3))
    return result


class Causal(TestCase):
    def test_recovery(self):
        fake = SimpleNamespace(evaluate=frozen, grade=grade)
        old = frozen(step=11778, boundaries=list(ARMS), receipts=list(ARMS))
        pin = sha256(run.encode(old).encode()).hexdigest()
        with patch.object(run, "PARENT", pin):
            _, _, native = run.observe(fake, old)
            self.assertEqual([native[k] for k in ARMS], [1,2,3,4])
            with self.assertRaises(ValueError):
                run.observe(fake, dict(old, unexpected=True))
        with self.assertRaises(ValueError):
            run.observe(fake, old)

    def test_first_step_and_carry(self):
        ids, initial = sample(), np.full(256, 6.)
        y = tuple(ids[-256:].tolist())
        exact, short = s.postings(ids)
        a, err = s.score(initial, y, exact, short)
        self.assertLess(err, 1e-11)
        self.assertEqual(a[0,0], a[2,0])
        self.assertEqual(a[3,0], a[4,0])
        self.assertAlmostEqual(a[4,0], -math.log((63*math.exp(-6)+1)/64))
        self.assertTrue(exact[1])
        self.assertNotEqual(a[0,1], a[1,1])
        self.assertNotEqual(a[1,1], a[2,1])
        self.assertEqual(a[2,1], a[4,1])
        self.assertFalse(np.array_equal(a[2], a[3]))
        # Independent interface for the previous online and keyed stages.
        reader = Reader(ids[:3840].tolist())
        for i, token in enumerate(y):
            reader.predict()
            self.assertAlmostEqual(reader.observe(token, 6.), a[2,i], places=11)
        self.assertLessEqual(max(np.cumsum(a[4]-a[2])), math.log(2)+1e-12)
        other = ids.copy()
        other[3840:] = 900
        b = s.score(initial, tuple(other[-256:].tolist()), *s.postings(other))[0]
        self.assertNotEqual(b[4,0], a[4,0])
        self.assertTrue(np.array_equal(a, s.score(initial, y, exact, short)[0]))

    def test_rolling_prefix(self):
        ids = sample()
        exact, short = s.postings(ids)
        for cut in (0, 1, 31, 32, 127, 255):
            alt = ids.copy()
            alt[3840+cut:] += 4000
            rows, choices = s.postings(alt)
            self.assertEqual(rows[:cut+1], exact[:cut+1])
            self.assertEqual(choices[:cut+1], short[:cut+1])
        _, f, a = s.forecast(s.reset(), (), short[0], 3840)
        self.assertEqual(f.channels, a.channels)
        self.assertNotEqual(a.observe(106, 6.)[1].logits, a.prior.logits)
        self.assertEqual(a, s.forecast(s.reset(), (), short[0], 3840)[-1])

    def test_no_hits_bad_posting_and_closed_gate(self):
        seq = np.arange(4096)
        exact, short = s.postings(seq)
        result = s.score(np.ones(256), tuple(seq[-256:].tolist()), exact, short)[0]
        self.assertTrue((result == 1.).all())
        with self.assertRaises(ValueError):
            s.forecast(s.reset(), (), (((3840,10),),(),()), 3840)
        with self.assertRaises(ValueError):
            s.forecast(s.reset(), ((8,12,4),), (((6,10),),(),()), 3840)
        with self.assertRaises(ValueError):
            s.forecast(s.reset(), (), short[0], 3841)
        with self.assertRaises(ValueError):
            s.postings(np.full(4096, 248044))

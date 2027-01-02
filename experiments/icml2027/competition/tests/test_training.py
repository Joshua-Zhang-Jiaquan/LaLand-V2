"""Synthetic optimizer, schedule, ordering and recovery checks."""

from dataclasses import replace
from hashlib import sha256
import unittest
from unittest.mock import patch

import numpy as np

from competition import training as tr
from sketch_law import Batch
from sketch_trial.training import TrainingRow


def make_row():
    n = 256
    ptr = np.arange(n+1, dtype=np.int32) * 15
    ids = np.tile(np.arange(15, dtype=np.int32), n)
    lp = np.full(n*15, -np.log(24.))
    x = np.zeros((n*15, 40), dtype=np.float32)
    x[:, 0] = 1.
    x[:, 1] = (ids == 0)
    b = Batch(ptr, ids, lp, x)
    return TrainingRow(0, "S", "", b, np.zeros(n, np.int32), lp[::15].copy())


class TestTraining(unittest.TestCase):
    def test_order_and_initialization(self):
        rows = tr.permutations()
        self.assertFalse(rows.flags.writeable)
        self.assertEqual(rows.shape, (32, 192))
        rng = np.random.Generator(np.random.PCG64(42))
        for row in rows:
            np.testing.assert_array_equal(row, rng.permutation(192))
        self.assertEqual(len(set(map(bytes, rows))), 32)
        s = [tr.start(k) for k in tr.MODES]
        self.assertEqual(len({x.digest() for x in s}), 3)
        for v in s:
            self.assertEqual(v.params.tobytes(), s[0].params.tobytes())
            self.assertFalse(v.params[-16:].any())
            self.assertEqual(v.step, 0)
        self.assertAlmostEqual(tr.rate(1), .01/48)
        self.assertAlmostEqual(tr.rate(48), .01)
        self.assertAlmostEqual(tr.rate(1536), .001)
        self.assertTrue(all(tr.rate(i) > tr.rate(i+1) for i in range(48, 1536)))

    def test_first_update_from_definition(self):
        for g in [0., .0001, 2.]:
            start = tr.start("fixed")
            f = np.full(1168, g)
            before = start.digest()
            new, norm = tr.update(start, f)
            self.assertAlmostEqual(norm, np.sqrt(1168)*g)
            grad = g / max(1., np.sqrt(1168)*g)
            expected = start.params - (.01 / 48) * (.01 * start.params + grad / (grad+1e-8))
            np.testing.assert_allclose(new.params, expected, rtol=0., atol=3e-16)
            self.assertEqual(before, start.digest())
            self.assertEqual(new.step, 1)
            np.testing.assert_allclose(new.first, .1*grad)
            np.testing.assert_allclose(new.second, .01*grad**2)

    def test_replay_and_identity(self):
        sample = make_row()
        visited = []
        def fetch(i):
            visited.append(i)
            return replace(sample, index=i)
        def oracle(b, theta, params, mode, labels, target):
            return .5 + visited[-1]/200., np.full_like(params, .003*(visited[-1]+1))
        with patch.object(tr, "objective", oracle):
            state, first = tr.epoch(tr.start("update"), np.zeros(40), fetch)
            clone = tr.State(state.mode, state.step,
                             *(a.copy() for a in (state.params, state.first, state.second)))
            a, b = tr.epoch(state, np.zeros(40), fetch)
            c, d = tr.epoch(clone, np.zeros(40), fetch)
        rows = tr.permutations()
        self.assertEqual(a.digest(), c.digest())
        self.assertEqual(b, d)
        self.assertEqual(first["after"], b["before"])
        self.assertEqual(first["order"], sha256(rows[0].tobytes()).hexdigest())
        self.assertAlmostEqual(first["loss"], .5 + 95.5/200.)
        self.assertEqual(first["candidates"], 15*192*256)
        self.assertEqual(visited, rows[0].tolist() + rows[1].tolist()*2)

    def test_real_update_on_generated_words(self):
        seed = tr.start("once")
        row = make_row()
        alt, loss, norm, n = tr._batch(seed, np.zeros(40), [2, 5, 9, 3],
                                       lambda i: replace(row, index=i))
        self.assertAlmostEqual(loss, np.log(24.))
        self.assertGreater(norm, 0.)
        self.assertEqual(n, 4*256*15)
        self.assertTrue(alt.params[-16:].any())
        self.assertFalse(seed.params[-16:].any())

    def test_invalid_cases(self):
        a = tr.start("once")
        for bad in (True, 0, 1537, 77.):
            with self.assertRaises(ValueError):
                tr.rate(bad)
        for v in (replace(a, step=1), replace(a, mode="other"), replace(a, second=-np.ones(1168)),
                  replace(a, params=np.zeros(1168)), replace(a, step=1536)):
            with self.assertRaises(ValueError):
                tr.epoch(v, np.zeros(40), None)
        for bad in (np.ones(40), np.full(1168, np.nan), np.ones(1168, dtype=np.float32)):
            with self.assertRaises(ValueError):
                tr.update(a, bad)
        for order in ([1, 2, 3, 3], [192, 1, 2, 3], [-1, 1, 2, 3]):
            with self.assertRaises(ValueError):
                tr._batch(a, np.zeros(40), order, None)
        row = make_row()
        for fetch in (lambda i: row, lambda i: replace(row, index=i, arm="L")):
            with self.assertRaises(ValueError):
                tr._batch(a, np.zeros(40), [7, 3, 10, 17], fetch)

"""A missing semantic key has no mass in either view, even close to the cut."""

import unittest
import numpy as np

from semantic_crop.gate import share


class ConfidenceGate(unittest.TestCase):
    def setUp(self):
        self.rows = np.array([0, 0, 71, 255, 255], np.int32)
        self.lag = np.array([3841, 3840, 3912, 4095, 4096], np.int32)
        self.q = np.array([0., .75, 0., 2.e-8, 0.])
        self.d = np.array([0., .25, 0., 1.e-8, 0.])
        self.parent = np.full(5, .03)

    def call(self, **args):
        return share(self.q, self.d, self.parent, self.lag, self.rows, **args)

    def test_boundary_and_sensitivity(self):
        for v in (0., .5, 1.):
            with np.errstate(all="raise"):
                g, mask = self.call(missing=v)
            np.testing.assert_array_equal(mask, [True, False, True, False, True])
            np.testing.assert_array_equal(g[~mask], (self.q[~mask] / (self.q[~mask]+self.d[~mask])))
            np.testing.assert_array_equal(g[mask], np.full(3, v))
            np.testing.assert_array_equal(self.q[mask]+self.d[mask], np.zeros(3))
            np.testing.assert_array_equal(np.rint(20*g[mask]).astype(np.int8), np.full(3, int(20*v)))

    def test_full_keys(self):
        with self.assertRaises(ValueError):
            self.call(width=16384)
        self.q += 1.e-8
        self.d += 1.e-8
        g, mask = self.call(width=16384)
        np.testing.assert_array_equal(g, self.q/(self.q+self.d))
        self.assertFalse(mask.any())

    def test_fail_closed(self):
        for field, index, value in [("lag", 0, 0), ("lag", 1, 16129), ("rows", 0, -1),
                                    ("rows", 0, 256), ("d", 0, .1), ("q", 1, 0.),
                                    ("parent", 0, 0.), ("q", 1, np.nan), ("d", 1, np.inf)]:
            with self.subTest(field=field, value=value):
                arr = getattr(self, field)
                old = arr[index]
                arr[index] = value
                with self.assertRaises(ValueError):
                    self.call()
                arr[index] = old
        for params in [dict(width=256), dict(length=16385), dict(missing=.9),
                       dict(missing=False), dict(width=4096.)]:
            with self.assertRaises(ValueError):
                self.call(**params)

    def test_near_future_does_not_count(self):
        rows = np.arange(256, dtype=np.int32)
        # A word is seen before the crop, then accepted at the first suffix slot.
        lag = np.where(rows == 0, 3841, rows)
        stream = np.where(rows == 0, 0., .25)
        g, missing = share(stream, stream*3, np.full(256, .1), lag, rows)
        self.assertTrue(missing[0])
        self.assertFalse(missing[1:].any())
        np.testing.assert_array_equal(g, np.where(rows == 0, .5, .25))

"""Independent checks from generated prompt arrays."""
import unittest

import numpy as np

from ridge_inverse import reference, solve


class Direct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(123)
        k = rng.normal(size=(16384, 64))
        k /= np.linalg.norm(k, axis=1, keepdims=True)
        k[[16128, 16131, 16383]] = 0.
        words = rng.integers(0, 125, 16384, dtype=np.int32)
        words[16128] = 222
        ptr = 4 * np.arange(257, dtype=np.int32)
        ids = np.tile(np.array([7, 22, 222, 999], np.int32), 256)
        cls.args = k, words, ptr, ids
        cls.items = {m: solve.trace(*cls.args, m, diagnose=True) for m in ("I0", "I1")}

    def test_all_positions(self):
        a = reference.verify(*self.args, self.items)
        self.assertEqual((a["queries"], a["zero"], a["listed"]), (256, 3, 1024))
        for m in ("I0", "I1"):
            for k in ("signal", "direction", "excess"):
                self.assertLess(a["maxima"][m][k], 1.e-11)
        self.assertLess(a["maxima"]["I1"]["relative"], a["maxima"]["I0"]["relative"])

    def test_reject_signal_and_direction_tamper(self):
        for k in ("I0", "I1"):
            for j in range(2):
                broken = dict(self.items)
                broken[k] = tuple(a.copy() for a in self.items[k])
                broken[k][j][1, 0] += .001
                with self.assertRaises(ValueError):
                    reference.verify(*self.args, broken)

    def test_missing_arm_and_duplicate_support(self):
        with self.assertRaises(ValueError):
            reference.verify(*self.args, {"I0": self.items["I0"]})
        ids = self.args[-1].copy()
        ids[1] = ids[0]
        with self.assertRaises(ValueError):
            reference.verify(*self.args[:-1], ids, self.items)

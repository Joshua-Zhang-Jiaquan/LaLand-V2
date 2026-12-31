import unittest
import numpy as np
from order_65.paired import paired, compare


class Check(unittest.TestCase):
    def test_weights(self):
        v = np.array([1] * 20 + [-1] * 20)
        s = paired(v)
        self.assertEqual(s["ci95"], [0.0, 0.0])
        self.assertEqual(s["mean"], 0.0)
        self.assertEqual(s["increased"], 20)
        self.assertEqual(s["decreased"], 20)
        compare(s, v)
        with self.assertRaises(ValueError):
            compare(dict(s, ci95=[0.0, 0.01]), v)

    def test_exclusions(self):
        for v in (np.ones(40), np.ones(39, dtype=int), np.full(40, 3)):
            with self.assertRaises(ValueError):
                paired(v)

    def test_pairing(self):
        x = np.array([1, 0, -1, 1, 0] * 8)
        y = paired(x)
        z = paired(-x)
        np.testing.assert_allclose(y["ci95"], [-a for a in z["ci95"][::-1]])
        self.assertEqual(y["increased"], z["decreased"])

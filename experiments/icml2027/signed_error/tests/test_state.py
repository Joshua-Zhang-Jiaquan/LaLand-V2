import unittest

import numpy as np

from signed_error.state import MODES, storage, trace


def example():
    # Word 7 has signed errors 3/4, -1/8, -1/2 on three distinct basis keys.
    # Word 9 is accepted on an empty row before its first offer.
    keys = np.eye(3)[[0, 2, 1, 2, 0]]
    keys[-1] = 0
    directions = np.array([[0, 0, 0], [1, 1, 1], [2, 0, 0], [3, 1, 0],
                           [2, -1, 1]], np.float64)
    labels = np.array([7, 9, 8, 9, 248069], np.int32)
    ptr = np.array([0, 2, 2, 5, 6, 9], np.int32)
    words = np.array([7, 8, 8, 7, 9, 7, 7, 8, 248069], np.int32)
    probs = np.array([.25, .5, .5, .125, .25, .5, 0, 0, 1])
    return keys, directions, labels, ptr, words, probs


class StreamingTest(unittest.TestCase):
    def test_controls(self):
        self.assertEqual(MODES, ("L", "W", "Y", "P", "M"))
        inputs = example()
        for x in inputs:
            x.flags.writeable = False
        out = {mode: trace(*inputs, mode) for mode in MODES}
        v = np.array([0, 0, .25, .1875, 0, .296875, .546875, .5, 0])
        scale = np.sqrt(1 + v)
        for values in out.values():
            self.assertEqual(values.shape, (9, 3))
            self.assertEqual(values.dtype, np.float64)
            np.testing.assert_array_equal(values[[0, 1, 4, 8]], 0)
            np.testing.assert_allclose(values[:, 1], np.log1p(v), atol=1e-15, rtol=0)
        np.testing.assert_allclose(out["M"][:, 0] * scale,
                                   [0, 0, -.5, .75, 0, .625, .125, 0, 0], atol=1e-15)
        np.testing.assert_allclose(out["M"][:, 2] * scale,
                                   [0, 0, -1, 1.5, 0, 2.125, 1.125, -1.5, 0], atol=1e-15)
        np.testing.assert_allclose(out["P"][:, 2] * scale,
                                   [0, 0, -1, 1.5, 0, .375, 1., 1.5, 0], atol=1e-15)
        np.testing.assert_array_equal(out["L"][:, 2],
                                      [0, 0, -.5, .75, 0, -.125, -.5, .5, 0])
        for mode in ("L", "P"):
            np.testing.assert_array_equal(out[mode][:, :2], out["M"][:, :2])
        np.testing.assert_allclose((out["W"] + out["Y"])[:, ::2], out["M"][:, ::2],
                                   rtol=0, atol=1e-15)
        np.testing.assert_allclose(out["Y"][:, 0] * scale, [0, 0, 0, 1, 0, 1, 1, 1, 0])
        np.testing.assert_allclose(out["W"][:, 2] * scale,
                                   [0, 0, -1, -.5, 0, -.875, -.875, -.5, 0])

    def test_current_and_future_labels_are_hidden(self):
        inputs = example()
        changed = example()
        changed[2][2:] = [7, 7, 7]
        changed[0][2:] = 0
        changed[1][3:] = 0
        changed[4][5:] = [1, 2, 3, 4]
        changed[5][2:] = 0
        prefix = tuple(x[:k] for x, k in zip(inputs, (3, 3, 3, 4, 5, 5)))
        for mode in MODES:
            a = trace(*inputs, mode)
            np.testing.assert_array_equal(a[:5], trace(*changed, mode)[:5])
            np.testing.assert_array_equal(a[:5], trace(*prefix, mode))
            # A changed label alone is observable only after acceptance.
            b = example()
            b[2][2] = 7
            other = trace(*b, mode)
            np.testing.assert_array_equal(a[:5], other[:5])
            self.assertEqual(np.array_equal(a[5:], other[5:]), mode == "W")
            np.testing.assert_array_equal(trace(*inputs, mode), a)

    def test_zero_keys_zero_and_unit_mass(self):
        x = np.zeros((3, 1))
        y = np.array([4, 5, 4], np.int32)
        args = x, x + 4, y, np.arange(4, dtype=np.int32), np.full(3, 4, np.int32), np.array([0., 1., 0.])
        for mode in ("M", "P"):
            np.testing.assert_array_equal(trace(*args, mode), [[0, 0, 0], [1, 0, 0], [0, 0, 0]])
        np.testing.assert_array_equal(trace(*args, "L")[:, 2], [0, 1, -1])

    def test_empty_and_capacity(self):
        x = np.zeros((256, 64))
        labels = np.zeros(256, np.int32)
        ids = np.arange(256 * 79, dtype=np.int32)
        ptr = np.arange(257, dtype=np.int32) * 79
        p = np.full(ids.shape, 1 / 79)
        for mode in MODES:
            self.assertEqual(trace(x[:1], x[:1], labels[:1], ptr[:2] * 0,
                                   ids[:0], p[:0], mode).shape, (0, 3))
        np.testing.assert_array_equal(trace(x, x, labels, ptr, ids, p, "M"), 0)
        for mode, expected in zip(MODES, (981516, 11174412, 11174412, 21690892, 11174412)):
            self.assertEqual(storage(mode), expected)
        self.assertEqual(storage("P", d=1, n=2), 2 * 248070 + 2 * 79 * 8 * 5)
        for args in (("bad",), ("M", 65), ("M", 0), ("P", 64, 257), ("Y", 1, False)):
            with self.assertRaises(ValueError):
                storage(*args)

    def test_reject_layout(self):
        for i in range(6):
            for change in (lambda a: a[:-1], lambda a: a.tolist(),
                           lambda a: a.astype(np.float32), lambda a: a[..., None]):
                args = list(example())
                args[i] = change(args[i])
                with self.assertRaises(ValueError):
                    trace(*args, "M")
        for shape in ((257, 1), (1, 65), (0, 1), (1, 0)):
            x = np.zeros(shape)
            with self.assertRaises(ValueError):
                trace(x, x, np.zeros(shape[0], np.int32), np.zeros(shape[0] + 1, np.int32),
                      np.zeros(0, np.int32), np.zeros(0), "W")
        with self.assertRaises(ValueError):
            trace(*example(), "m")
        with self.assertRaises(ValueError):
            trace(np.zeros((1, 1)), np.zeros((1, 1)), np.zeros(1, np.int32),
                  np.array([0, 80], np.int32), np.arange(80, dtype=np.int32), np.zeros(80), "L")

    def test_reject_values(self):
        cases = [(0, 0, [np.inf, 0, 0]), (0, 1, [1.0000000002, 0, 0]),
                 (0, 1, [1e-250, 0, 0]), (1, 0, [np.nan, 0, 0]), (1, 3, [3, 3, 0]),
                 (2, 1, -1), (2, 4, 248070), (3, 0, 1), (3, 1, 3), (3, 5, 8),
                 (3, 2, -2147483648), (4, 0, -1), (4, 2, 248070), (4, 6, 8),
                 (5, 0, .500000000002), (5, 0, -1e-13), (5, 8, 1.0000000000001),
                 (5, 7, np.nan), (5, 1, np.inf)]
        for i, j, value in cases:
            args = example()
            args[i][j] = value
            with self.subTest(i=i, j=j, value=value), self.assertRaises(ValueError):
                trace(*args, "W")

    def test_accept_roundoff(self):
        args = example()
        args[0][0, 0] = 1 + 5e-11
        args[1][0, 0] = 4.000000001
        args[5][0] = .5 + 5e-13
        self.assertTrue(np.isfinite(trace(*args, "P")).all())

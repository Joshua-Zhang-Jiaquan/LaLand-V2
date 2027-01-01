"""Tiny generated pages and scalar checks only."""
import unittest
import numpy as np

from neural_pairs import White, optimize
from neural_pairs.__main__ import panel
from value_contrast.__main__ import invariant
from value_contrast.score import Scalar, encoders
from value_difference.__main__ import (DISTANCES, Difference, check_translation, distance,
                                       shifts, view)


class TestDistance(unittest.TestCase):
    def test_shift(self):
        a = np.array([[2., -1.], [-.5, -.5], [1., 5.]])
        b = a + np.array([[1.], [-3.], [4.]])
        for k in DISTANCES:
            self.assertTrue(np.array_equal(distance(a, k), distance(b[:, ::-1], k)))
        self.assertFalse(np.array_equal(a.prod(1), b.prod(1)))
        self.assertEqual(shifts(a, b[:, ::-1]),
                         dict(midpoint_rms=np.sqrt(26/3), half_gap_rms=0.))
        self.assertEqual(shifts(a, a + [-1., 1.])["midpoint_rms"], 0.)
        check_translation(a)
        check_translation(np.random.default_rng(90).normal(size=(20, 2)) * 1e-7)

    def test_classifier(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(12, 2, 16, 16)).astype("f4")
        e = encoders(White.fit(x), x)["contrast"]
        y = np.tile([91, 90, 90, 91], 3)
        transfer = rng.normal(size=(5, 2, 16, 16)).astype("f4")
        for k in DISTANCES:
            h = Difference.fit(e, k, x, y)
            pin = h.fingerprint()
            gap = np.abs(np.diff(e(x), axis=1))
            z = gap if k == "absolute" else gap**2
            w, b = optimize((z - z.mean()) / z.std(), y)
            self.assertTrue(np.allclose(w, h.weight) and np.allclose(b, h.bias))
            self.assertEqual(invariant(h, transfer).shape, (5, 96))
            self.assertEqual(h.fingerprint(), pin)

    def test_effect_directions_and_parent_check(self):
        def e(x):
            return x.mean(axis=(2, 3))
        x = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])[:, :, None, None]
        y = np.array([91, 90, 90, 91])
        product = Scalar.fit(e, False, x, y)
        heads = {k: Difference.fit(e, k, x, y) for k in DISTANCES}
        heads["product"] = product
        data = dict(raw=np.tile(x + 5., (48, 1, 1, 1)), labels=np.tile(y - 90, 48))
        baseline = []
        panel(baseline, [], product(data["raw"]), data["labels"] + 90, True)
        args = (heads, data, np.arange(192), np.arange(12)[None])
        result, _ = view(*args, baseline[0])
        for effect in result["effects"].values():
            self.assertGreater(effect["loss"]["ci95"][0], 0.)
            self.assertEqual(effect["complete"]["ci95"], [1., 1.])
        with self.assertRaises(ValueError):
            view(*args, {})

    def test_bad(self):
        for bad in (np.ones((2, 3)), np.ones((2, 2), dtype="f4"), np.full((2, 2), np.inf)):
            with self.assertRaises(ValueError):
                distance(bad, "absolute")
        with self.assertRaises(ValueError):
            Difference.fit(lambda x: x, "squared", np.ones((4, 2)), np.arange(4))

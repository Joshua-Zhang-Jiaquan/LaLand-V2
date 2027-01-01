"""Tiny NumPy checks. These tests never import Torch."""
import unittest
import numpy as np

from isolated_vjp.metrics import CHUNK, errors, snapshot


def sample(*rows):
    return snapshot(tuple(np.asarray(r, np.float32) for r in rows))


class Metric(unittest.TestCase):
    def test_first_repeat_as_reference_across_both_directions(self):
        ref = sample([0.], [1.])
        second, third = sample([2e-5], [1.]), sample([0.], [1.003])
        result = errors(ref, second, third)
        self.assertFalse(result["hash_equal"])
        self.assertAlmostEqual(result["max_abs"], float(np.float32(1.003)) - 1.)
        self.assertAlmostEqual(result["max_fraction"], float(np.float32(2e-5)) / 1e-5)
        self.assertLess(errors(ref, third)["max_fraction"], 1.5)

    def test_signed_zero_and_chunk_tail(self):
        positive, negative = sample([0.]), sample([-0.])
        self.assertEqual(errors(positive, positive, positive),
                         dict(hash_equal=True, max_abs=0., max_fraction=0.))
        self.assertEqual(errors(positive, negative),
                         dict(hash_equal=False, max_abs=0., max_fraction=0.))
        a = np.zeros(CHUNK + 1, np.float32)
        b = a.copy()
        b[-1] = 2.
        self.assertEqual(errors(sample(a), sample(b))["max_abs"], 2.)

    def test_malformed(self):
        for x in (np.ones(2, np.float64), np.ones(0, np.float32),
                  np.full(2, np.inf, np.float32), np.ones(4, np.float32)[::2]):
            with self.assertRaises(ValueError):
                snapshot((x,))
        with self.assertRaises(ValueError):
            errors(sample([1., 2.]), sample([[1., 2.]]))
        with self.assertRaises(ValueError):
            errors(sample([1., 2.]), sample([1.], [2.]))

    def test_repeat_variation_distinct_from_mode_difference(self):
        from unittest.mock import patch
        import isolated_vjp as probe
        from isolated_vjp.tests.test_contract import FakeRuntime

        observations = [("page_read", dict(forward=sample([1.]), backward=sample([v])))
                        for v in (1., 2., 4., 2., 2., 2.)]
        with patch.object(probe, "_sample", side_effect=observations):
            result = probe._observe(FakeRuntime(), None, (1,), None)
        self.assertEqual(result["default"]["backward"]["max_abs"], 3.)
        strict = result["deterministic"]
        self.assertTrue(strict["backward"]["hash_equal"])
        self.assertTrue(strict["vs_default"]["forward"]["hash_equal"])
        self.assertEqual(strict["vs_default"]["backward"]["max_abs"], 1.)

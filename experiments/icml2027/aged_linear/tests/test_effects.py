"""Synthetic two-history counterexamples retain both controls and paired signs."""

from unittest import TestCase
import numpy as np
from aged_linear.effects import measure, comparison


class TestPaired(TestCase):
    def fixture(self):
        src = np.full((36, 2, 18, 8, 32), 5, dtype=np.float32)
        vals = np.full((36, 2, 2, 4, 2, 8, 32), 5, dtype=np.float32)
        vals[:, :, 0, 1] -= 1
        vals[:, :, 0, 3] -= 0.5
        return vals, src

    def test_positive(self):
        values = measure(*self.fixture())
        self.assertEqual(values["off", "vs_count"][2, 0], 0.5)
        doc = comparison(values, values)
        self.assertTrue(doc["criteria"]["conjunction"])
        self.assertEqual(doc["primary"]["later"]["live.identity"]["positive"], 36)
        self.assertEqual(doc["change"]["first"]["off.vs_full"]["ties"], 36)

    def test_unknown_identity(self):
        x, src = self.fixture()
        x[:, :, 1, 1] = x[:, :, 0, 1]
        values = measure(x, src)
        doc = comparison(values, values)
        self.assertFalse(doc["criteria"]["positive"]["identity"])
        self.assertFalse(doc["criteria"]["conjunction"])
        x[0, 0, 1, 2] += 1
        with self.assertRaises(ValueError):
            measure(x, src)

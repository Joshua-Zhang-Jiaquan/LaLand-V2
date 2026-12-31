"""A scalar can meet the relative criterion even when the absolute alarm fires."""

import unittest
from width_checks import _differences, LOSSES


class Bounds(unittest.TestCase):
    def record(self, delta, maximum=0):
        row = dict.fromkeys(LOSSES, 1.0)
        d = dict.fromkeys(LOSSES, 0.0)
        d["grad"] = delta
        entry = dict(loss_differences=d, values=11523, max_abs=maximum)
        return _differences([([entry] * 8, row)], False)

    def test_sufficient_relative_evidence(self):
        r = self.record(0.0002)
        self.assertTrue(r["drift_alarm"])
        self.assertTrue(r["scalar_bound_sufficient"])
        self.assertTrue(r["sample_absolute_bound_sufficient"])
        self.assertAlmostEqual(r["max_fraction_of_logged_scalar_tolerance"], 0.1)

    def test_unsigned_difference_and_extrema(self):
        self.assertFalse(self.record(0.002001)["scalar_bound_sufficient"])
        self.assertFalse(self.record(0, 0.000011)["sample_absolute_bound_sufficient"])
        with self.assertRaises(ValueError):
            self.record(0.0021)

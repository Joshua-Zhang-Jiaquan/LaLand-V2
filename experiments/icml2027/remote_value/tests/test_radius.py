"""The public parent fixes a nonzero minimum radius, without loading any histories."""

import unittest

from remote_value import parent
from remote_value.table import _check_radius, _minimum_radius


class OrderStatistics(unittest.TestCase):
    def test_prior(self):
        effect = parent()["contrasts"]["recent"]
        self.assertAlmostEqual(_minimum_radius(effect), .10687650386903735)
        self.assertLess(effect["mean"] - _minimum_radius(effect), 0.)
        with self.assertRaisesRegex(ValueError, "too narrow"):
            _check_radius(effect, 1.)
        _check_radius(effect, 2.)

    def test_linear_quantile(self):
        # Upper quantile interpolates from a third positive-effect example.
        row = dict(excluded=3, scale=.12, mean=.05, trimmed=0., ci95=[-.2, .2])
        self.assertAlmostEqual(_minimum_radius(row), (.2 - .025 * .5) / .975 - .05)
        self.assertEqual(_minimum_radius(dict(row, excluded=2)), 0.)
        self.assertEqual(_minimum_radius(dict(row, scale=0.)), 0.)
        with self.assertRaisesRegex(ValueError, "paired draw"):
            _minimum_radius(dict(row, ci95=[0., .6]))

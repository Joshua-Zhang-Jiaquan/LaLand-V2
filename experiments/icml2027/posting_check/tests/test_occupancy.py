"""Finite probabilities on small indexed streams, with no model or dataset."""

from decimal import getcontext
import itertools
import unittest

from posting_check import occupancy as o


class PageCounts(unittest.TestCase):
    def test_page_with_repeats(self):
        # Two target buckets among three. One target seen on a previous page
        # is forbidden even if its other occurrence would be in a later slot.
        self.assertEqual(o._page(2, 3, 2), [[1, 6, 2], [0, 1, 3], [0, 0, 1]])
        self.assertEqual(o.probabilities(1, 1, 2, 2), (0.25, 1.0, 0.75))
        self.assertEqual(o.probabilities(2, 1, 1, 1), (0.0, 0.0, 0.0))

    def test_tiny_cases(self):
        before = getcontext().prec
        for p, k, b, d in itertools.product(range(5), range(4), range(1, 5), range(1, 5)):
            if k > b:
                continue
            with self.subTest(p=p, k=k, b=b, d=d):
                observed = o.probabilities(p, k, b, d)
                reference = o.alternate.probabilities(p, k, b, d)
                for x, y in zip(observed, reference, strict=True):
                    self.assertAlmostEqual(x, y, places=14)
        self.assertEqual(getcontext().prec, before)

    def test_dimension_errors(self):
        for args in (
            (1, True),
            (True, 2),
            (1, -1),
            (1, 1, 1, False),
            (-1, 2),
            (1, 2, 1),
            (1, 1, 0),
            (1, 1, 1, 0),
        ):
            with self.assertRaises(ValueError):
                o.probabilities(*args)

    def test_monotonic_dimensions_and_guard(self):
        run = o.report()
        self.assertEqual(len(run["rows"]), 18)
        self.assertGreater(run["primary_gain"], 0)
        for key in ("original", "bounded", "event_lower_bound"):
            for length in o.LENGTHS:
                row = [r[key] for r in run["rows"] if r["length"] == length]
                self.assertEqual(row, sorted(row, reverse=True))
            for k in o.TARGETS:
                row = [r[key] for r in run["rows"] if r["distinct_buckets"] == k]
                self.assertEqual(row, sorted(row, reverse=True))

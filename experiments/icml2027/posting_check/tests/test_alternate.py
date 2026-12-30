"""Exhaust tiny generic bucket sequences with no panel or model inputs."""

from decimal import localcontext
from itertools import product
import unittest

from posting_check.alternate import probabilities


def _enumerate(pages, targets, buckets, draws):
    empty = acceptable = distinct = 0
    for sequence in product(range(buckets), repeat=pages * draws):
        positions = [[i for i, value in enumerate(sequence) if value == t] for t in range(targets)]
        empty += not any(positions)
        acceptable += all(len({i // draws for i in hits}) <= 1 for hits in positions)
        distinct += all(len(hits) <= 1 for hits in positions)
    total = buckets ** (pages * draws)
    return empty / total, acceptable / total, distinct / total


class Occupancy(unittest.TestCase):
    def test_exhaust_small_alphabets(self):
        for pages, buckets, draws in product(range(4), range(1, 5), range(1, 4)):
            if buckets ** (pages * draws) > 8192:
                continue
            for targets in range(buckets + 1):
                args = pages, targets, buckets, draws
                with self.subTest(shape=args):
                    result = probabilities(*args)
                    self.assertEqual(result, _enumerate(*args))
                    self.assertEqual(tuple(map(type, result)), (float,) * 3)

    def test_repetition_on_one_page(self):
        self.assertEqual(probabilities(2, 1, 2, 2), (1 / 16, 7 / 16, 5 / 16))
        self.assertEqual(probabilities(2, 2, 2, 2), (0.0, 1 / 8, 0.0))
        self.assertEqual(probabilities(1, 1, 1, 3), (0.0, 1.0, 0.0))
        self.assertEqual(probabilities(3, 2, 3, 1), (1 / 27, 13 / 27, 13 / 27))

    def test_multiple_equal_size_sets_and_nonuniform_sizes(self):
        # Two different historical pages can hit equal-sized target sets.
        # The first case also allows unequal-sized sets covering all four buckets.
        self.assertEqual(probabilities(2, 4, 4, 3), _enumerate(2, 4, 4, 3))
        with localcontext() as decimal_context:
            decimal_context.prec = 3
            self.assertEqual(probabilities(3, 3, 3, 2), _enumerate(3, 3, 3, 2))
            self.assertEqual(decimal_context.prec, 3)

    def test_invalid_dimensions(self):
        for args in (
            (-1, 1, 2, 1),
            (1, -1, 2, 1),
            (1, 3, 2, 1),
            (1, 0, 0, 2),
            (1, 1, 2, 0),
            (True, 1, 2, 1),
            (1, 1.0, 2, 1),
            (1, 1, 2.0, 1),
            (1, 1, 2, False),
        ):
            with self.assertRaises(ValueError):
                probabilities(*args)

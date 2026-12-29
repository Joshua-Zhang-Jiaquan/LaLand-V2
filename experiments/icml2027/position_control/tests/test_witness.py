"""Generated placement witnesses. Each movable boundary here is set by hand."""

from copy import deepcopy
from itertools import product
import unittest

from position_control.witness import classify


QUERY = list(range(16))


def views(first, start, second=None, other=16):
    rows = [first.copy(), second.copy() if second is not None else [-1] * 16]
    result = []
    for _ in range(4):
        result.append(deepcopy(rows))
        for page, edge in zip(rows, (start, other), strict=True):
            if edge < 16:
                page.insert(edge, page.pop())
    return result


def padded(reply):
    return reply + [-2] * (4 - len(reply))


class TestWitness(unittest.TestCase):
    def test_reply_extent_including_last_legal_shift(self):
        first = list(range(248054, 248070))
        pairs = views(first, 0)
        for n in range(1, 5):
            for spare, expected in enumerate((0, 2, 2, 4)):
                i = 16 - n - spare
                with self.subTest(length=n, spare=spare):
                    truth = padded(first[i : i + n])
                    self.assertEqual(classify(QUERY, pairs, truth, False), expected)
        # A wrong continuation never qualifies, even with an eligible start.
        self.assertEqual(classify(QUERY, pairs, padded([first[1], first[3]]), False), 0)
        self.assertEqual(classify(QUERY, pairs, padded(first[-1:] + first[:1]), False), 0)

    def test_both_raw_pages_define_the_movable_region_before_masking(self):
        first, second = list(range(100, 116)), list(range(200, 216))
        first[5] = second[4]
        second[8] = QUERY[2]
        pairs = views(first, 6, second, 9)
        for both in (True, False):
            self.assertEqual(classify(QUERY, pairs, first[6:10], both), 4)
            self.assertEqual(classify(QUERY, pairs, padded(first[4:5]), both), 0)
            self.assertEqual(classify(QUERY, pairs, first[4:8], both), 0)
            self.assertEqual(classify(QUERY, pairs, padded(first[5:6]), both), 0)
        self.assertEqual(classify(QUERY, pairs, second[9:13], True), 4)
        self.assertEqual(classify(QUERY, pairs, second[9:13], False), 0)
        self.assertEqual(classify(QUERY, pairs, second[7:11], True), 0)

    def test_duplicate_first_id_and_duplicate_later_ids(self):
        first = list(range(40, 56))
        first[6] = first[5]
        pairs = views(first, 0)
        self.assertEqual(classify(QUERY, pairs, padded(first[5:6]), False), 0)
        self.assertEqual(classify(QUERY, pairs, first[4:8], False), 4)

    def test_short_and_empty_suffixes(self):
        first = QUERY[:14] + [17, 18]
        pairs = views(first, 14, QUERY, 16)
        self.assertEqual(pairs[3][0][-2:], [18, 17])
        self.assertEqual(classify(QUERY, pairs, padded([17]), True), 2)
        self.assertEqual(classify(QUERY, pairs, padded([18]), True), 0)
        self.assertEqual(classify(QUERY, views(QUERY, 16), padded([1]), False), 0)

    def test_all_transformations_checked_on_an_ineligible_row(self):
        first, second = list(range(20, 36)), list(range(70, 86))
        first[3] = QUERY[0]
        pairs = views(first, 4, second, 0)
        absent = padded([500])
        self.assertEqual(classify(QUERY, pairs, absent, False), 0)
        for k in (1, 2, 3):
            for side in (0, 1):
                changed = deepcopy(pairs)
                changed[k][side] = pairs[0][side]
                with self.subTest(k=k, side=side), self.assertRaises(ValueError):
                    classify(QUERY, changed, absent, False)
        wrong = [pairs[0], *reversed(pairs[1:])]
        with self.assertRaises(ValueError):
            classify(QUERY, wrong, absent, False)
        with self.assertRaises(ValueError):
            classify(QUERY, views(first, 5, second, 0), absent, False)

    def test_malformed_rows_rejected(self):
        pairs = views(list(range(20, 36)), 0)
        truth = padded([500])
        for bad in ([], [20] * 3, [-2] * 4, [20, -2, 21, -2], padded([-1]), padded([248070])):
            with self.subTest(truth=bad), self.assertRaises(ValueError):
                classify(QUERY, pairs, bad, False)
        for bad in (QUERY[:15], [-1] * 16, [248070] * 16, [False] * 16):
            with self.assertRaises(ValueError):
                classify(bad, pairs, truth, False)
        for bad in (pairs[:3], [pairs[0][:1]] * 4, [[None, QUERY]] * 4):
            with self.assertRaises(ValueError):
                classify(QUERY, bad, truth, False)
        for bad in ([-1] * 15 + [1], [-2] * 16, [248070] * 16, [1.0] * 16):
            with self.assertRaises(ValueError):
                classify(QUERY, views([30] * 16, 0, bad, 0), truth, False)
        with self.assertRaises(ValueError):
            classify(QUERY, pairs, truth, 1)

    def test_distinct_landing_bound_with_duplicate_competitors(self):
        pairs = views(QUERY[:12] + [80, 90, 90, 91], 12)
        self.assertEqual(classify(QUERY, pairs, padded([80]), False), 4)
        observed = set()
        for weights in product(range(3), repeat=4):
            wins = 0
            for first, _ in pairs:
                pooled = {}
                for token, weight in zip(first[12:], weights, strict=True):
                    pooled[token] = pooled.get(token, 0) + weight
                wins += pooled[80] > max(pooled[90], pooled[91])
            observed.add(wins)
        self.assertEqual(observed, {0, 1})

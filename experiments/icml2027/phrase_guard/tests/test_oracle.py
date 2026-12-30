"""Synthetic checks for the independent phrase reference."""

import unittest

import numpy as np

from phrase_guard import oracle


KEY = (1, 2, 3, 4, 5, 6, 7, 8)


def _prefix():
    pages = np.zeros((5, 16), dtype=np.int64)
    pages[0, 4:12] = KEY
    pages[0, 12:] = (20, 21, 22, 23)
    pages[-1] = 100
    pages[-1, 6:14] = KEY
    return pages


def _cover(page):
    # All adjacent pairs occur but a gap interrupts the phrase.
    page[:7] = KEY[:-1]
    page[-2:] = KEY[-2:]


class Uniqueness(unittest.TestCase):
    def test_visible_copy_excluded_and_native_output(self):
        prefix = _prefix().ravel()
        prefix.flags.writeable = False
        result = oracle.assess(prefix, 0, 4, 8)
        expected = dict(
            one=True,
            two=True,
            pairs=7,
            buckets=7,
            minimum=1,
            selected=(1000003 ^ (2 * 104729)) % (1 << 20),
            posting_rows=0,
            raw_one=0,
            raw_two=0,
            exact=True,
        )
        self.assertEqual(result, expected)
        for name, value in expected.items():
            self.assertIs(type(result[name]), type(value))

    def test_fragment_coverage_and_retention(self):
        for count, source, one, two, raw_one, raw_two in (
            (2, 0, True, True, 1, 1),
            (2, 1, True, True, 1, 1),
            (3, 0, False, True, 0, 2),
            (3, 1, False, False, 0, 0),
            (3, 2, False, False, 0, 0),
            (4, 0, False, False, 0, 0),
        ):
            with self.subTest(count=count, source=source):
                pages = _prefix()
                for i in range(1, count):
                    _cover(pages[i])
                pages[[0, source]] = pages[[source, 0]]
                result = oracle.assess(pages.ravel(), source, 4, 8)
                self.assertTrue(result["exact"])
                self.assertEqual(result["minimum"], count)
                self.assertEqual(result["posting_rows"], int(count in (2, 3)))
                self.assertIs(result["one"], one)
                self.assertIs(result["two"], two)
                self.assertEqual(result["raw_one"], raw_one)
                self.assertEqual(result["raw_two"], raw_two)

    def test_minimum_tie_uses_run_order_even_if_later_bucket_would_accept(self):
        pages = _prefix()
        pages[[0, 1]] = pages[[1, 0]]
        pages[0, :2] = KEY[:2]
        _cover(pages[2])
        pages[3, :7] = KEY[1:]
        result = oracle.assess(pages.ravel(), 1, 4, 8)
        self.assertEqual(result["minimum"], 3)
        self.assertEqual(result["selected"], (1000003 ^ (2 * 104729)) % (1 << 20))
        self.assertTrue(result["exact"])
        self.assertFalse(result["two"])
        self.assertEqual(result["raw_two"], 0)
        pages[3, -2:] = KEY[:2]
        later = oracle.assess(pages.ravel(), 1, 4, 8)
        self.assertEqual(later["selected"], ((2 * 1000003) ^ (3 * 104729)) % (1 << 20))
        self.assertTrue(later["two"])
        self.assertEqual(later["raw_two"], 2)

    def test_full_copy_without_room_and_both_pages_charged(self):
        for other in (1, 2):
            pages = _prefix()
            pages[other, -8:] = KEY
            first = oracle.assess(pages.ravel(), 0, 4, 8)
            self.assertFalse(first["exact"] or first["one"] or first["two"])
            self.assertEqual(first["raw_two"], 1)
            _cover(pages[3 - other])
            second = oracle.assess(pages.ravel(), 0, 4, 8)
            self.assertFalse(second["exact"] or second["one"] or second["two"])
            self.assertEqual(second["raw_two"], 2)

    def test_unknown_older_witness_still_enters_exhaustive_answer(self):
        pages = _prefix()
        pages[1] = pages[0]
        _cover(pages[2])
        for count in (3, 4):
            if count == 4:
                _cover(pages[3])
            result = oracle.assess(pages.ravel(), 1, 4, 8)
            self.assertEqual(result["minimum"], count)
            self.assertEqual(result["raw_two"], 0)
            self.assertFalse(result["exact"] or result["two"] or result["one"])

    def test_no_cross_page_copy(self):
        pages = _prefix()
        _cover(pages[1])
        pages[1, -4:] = KEY[:4]
        pages[2, :4] = KEY[4:]
        result = oracle.assess(pages.ravel(), 0, 4, 8)
        self.assertTrue(result["exact"])
        self.assertTrue(result["two"])

    def test_repeated_occurrences_count_pages_once(self):
        pages = _prefix()
        pages[0, :5] = KEY[:5]
        pages[0, 5:10] = KEY[:5]
        result = oracle.assess(pages.ravel(), 0, 0, 5)
        self.assertEqual(result["minimum"], 1)
        self.assertTrue(result["exact"] and result["one"])
        pages[3] = pages[0]
        duplicate = oracle.assess(pages.ravel(), 0, 0, 5)
        self.assertEqual(duplicate["minimum"], 2)
        self.assertFalse(duplicate["exact"] or duplicate["two"])

    def test_invalid_runs(self):
        prefix = _prefix().ravel()
        for args in ((False, 4, 8), (-1, 4, 8), (4, 4, 8), (0, 5, 8), (0, 0, 4), (1, 0, 5)):
            with self.assertRaises(ValueError):
                oracle.assess(prefix, *args)
        prefix[0] = 1 << 18
        with self.assertRaises(ValueError):
            oracle.assess(prefix, 0, 4, 8)


class Alignment(unittest.TestCase):
    def test_locality_missing_and_absolute_ids(self):
        pages = _prefix()
        pages[[0, 3]] = pages[[3, 0]]
        pages[1] = -100
        expected = (3, 4, 8, 6, (20, 21, 22, 23))
        for pair in ((3, 2), (2, 3), (3, -1), (-1, 3)):
            found = oracle.match(pages.ravel(), pair)
            self.assertEqual(found, expected)
            self.assertIs(type(found), tuple)
            self.assertTrue(all(type(v) is int for v in found[:4] + found[4]))
        self.assertIsNone(oracle.match(pages.ravel(), (-1, -1)))
        self.assertIsNone(oracle.match(pages.ravel(), (0, 2)))

    def test_ties_and_no_shorter_fallback(self):
        pages = _prefix()
        pages[1, -8:] = KEY
        self.assertIsNone(oracle.match(pages.ravel(), (0, 1)))
        pages[0, 11] = 0
        self.assertIsNone(oracle.match(pages.ravel(), (0, 1)))
        pages = _prefix()
        pages[-1] = KEY + KEY
        self.assertIsNone(oracle.match(pages.ravel(), (0, -1)))
        pages[0] = KEY + KEY
        pages[-1, -8:] = 100
        self.assertIsNone(oracle.match(pages.ravel(), (0, -1)))

    def test_too_few_distinct_pairs(self):
        pages = _prefix()
        pages[0, 4:12] = pages[-1, 6:14] = (1, 2) * 4
        self.assertIsNone(oracle.match(pages.ravel(), (0, -1)))

    def test_invalid_prefix_or_slots(self):
        prefix = _prefix().ravel()
        for bad in (prefix[:-1], prefix.astype(np.int32), prefix[::5], prefix.reshape(-1, 16)):
            with self.assertRaises(ValueError):
                oracle.match(bad, (0, -1))
        for pair in ((0, 0), (-2, 0), (0, 4), (False, -1), (0,), [0, 1]):
            with self.assertRaises(ValueError):
                oracle.match(prefix, pair)

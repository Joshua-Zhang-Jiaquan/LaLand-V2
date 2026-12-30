"""Generated lexical alignments with independent source and query offsets."""

import unittest

import numpy as np

from phrase_guard.matching import match


KEY = (7, 2, 13, 1, 0)
ADDRESS = (45, 11, 28, 3)
PAIR = (0, 1)


def pages(n=5):
    return np.arange(1000, 1000 + 16 * n, dtype=np.int64).reshape(n, 16)


def example(run=KEY, source=0, start=0, query=0):
    grid = pages()
    grid[source, start : start + len(run) + 4] = (*run, *ADDRESS)
    grid[-1, query : query + len(run)] = run
    return grid


class Alignment(unittest.TestCase):
    def test_all_eligible_offsets_and_both_slots(self):
        for width in range(5, 13):
            run = tuple(range(120, 120 + width))
            for start in range(13 - width):
                for query in range(17 - width):
                    grid = example(run, 3, start, query)
                    prefix = grid.ravel()
                    prefix.flags.writeable = False
                    for pair in ((3, 1), (1, 3)):
                        result = match(prefix, pair)
                        self.assertEqual(result, (3, start, width, query, ADDRESS))
                        self.assertIs(type(result), tuple)
                        self.assertIs(type(result[-1]), tuple)
                        self.assertTrue(all(type(i) is int for i in (*result[:4], *result[-1])))

    def test_missing_slots_and_absolute_numbering(self):
        grid = example(start=7, query=11)
        prefix = grid[[0, -1]].ravel()
        for pair in ((0, -1), (-1, 0)):
            self.assertEqual(match(prefix, pair), (0, 7, 5, 11, ADDRESS))
        self.assertIsNone(match(prefix, (-1, -1)))
        self.assertIsNone(match(prefix[-16:], (-1, -1)))
        self.assertIsNone(match(grid.ravel(), (1, 3)))

    def test_ignore_other_pages_and_preserve_input(self):
        grid = example(source=1)
        # Both a full rival and malformed IDs outside the nominated pair
        # are unobservable. A scan of the whole history would fail here.
        grid[2, :] = grid[1]
        grid[3, :] = -5
        saved = grid.copy()
        self.assertEqual(match(grid.ravel(), PAIR), (1, 0, 5, 0, ADDRESS))
        self.assertTrue(np.array_equal(saved, grid))
        self.assertIsNone(match(grid.ravel(), (2, 1)))
        with self.assertRaises(ValueError):
            match(grid.ravel(), (1, 3))

    def test_longest_ties_count_before_filters(self):
        for source, start in ((1, 4), (1, 11), (0, 10), (-1, 9)):
            grid = example()
            grid[source, start : start + 5] = KEY
            self.assertIsNone(match(grid.ravel(), PAIR))
        grid = example()
        grid[-1, 5] = 600
        grid[1, 10:] = (*KEY, 600)
        self.assertIsNone(match(grid.ravel(), PAIR))
        # A shorter rival on the same diagonal pattern leaves a unique match.
        grid[1, 10:] = (*KEY[:4], 400, 401)
        self.assertEqual(match(grid.ravel(), PAIR), (0, 0, 5, 0, ADDRESS))

    def test_no_cross_page_or_partial_continuation(self):
        grid = pages()
        grid[0, -3:] = KEY[:3]
        grid[1, :6] = (*KEY[3:], *ADDRESS)
        grid[-1, :5] = KEY
        self.assertIsNone(match(grid.ravel(), PAIR))
        for start in range(8, 12):
            grid = pages()
            grid.ravel()[start : start + 9] = (*KEY, *ADDRESS)
            grid[-1, -5:] = KEY
            self.assertIsNone(match(grid.ravel(), PAIR))
        grid = pages()
        grid[0] = grid[-1]
        self.assertIsNone(match(grid.ravel(), PAIR))

    def test_distinct_raw_pairs_and_relabeling(self):
        for run in (KEY[:4], (7, 8, 7, 8, 7, 8), (3, 4, 5, 3, 4, 5)):
            self.assertIsNone(match(example(run).ravel(), PAIR))
        grid = example()
        grid[1, :6] = grid[-1, 9:15] = (7, 8, 7, 8, 7, 8)
        self.assertIsNone(match(grid.ravel(), PAIR))
        # The second run contains four distinct pairs that occupy three buckets.
        for run in ((7, 8, 7, 8, 9, 10), (0, 0, 13, 102157, 28543)):
            prefix = example(run).ravel()
            self.assertEqual(match(prefix, PAIR), (0, 0, len(run), 0, ADDRESS))
            remapped = tuple(262143 - x for x in ADDRESS)
            self.assertEqual(match(262143 - prefix, PAIR), (0, 0, len(run), 0, remapped))

    def test_invalid_inputs(self):
        grid = example()
        prefix = grid.ravel()
        for bad in (None, grid, prefix.tolist(), prefix.astype(np.int32), prefix[:0], prefix[:-1]):
            with self.assertRaises(ValueError):
                match(bad, PAIR)
        for bad in (
            None,
            [0, 1],
            (),
            (1,),
            (0, 1, 2),
            (0, 0),
            (0, -2),
            (4, 0),
            (0, 5),
            (True, 0),
            (0, np.int64(1)),
        ):
            with self.assertRaises(ValueError):
                match(prefix, bad)
        for index in (0, 1, -1):
            for invalid in (-1, 1 << 18):
                bad = grid.copy()
                bad[index, 15] = invalid
                with self.assertRaises(ValueError):
                    match(bad.ravel(), PAIR)

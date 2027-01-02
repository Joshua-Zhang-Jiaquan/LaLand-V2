"""Generated traces only. Prefix oracles never inspect the candidate outcome."""

from unittest import TestCase

import numpy as np

from local_addresses import mapping


def encoded(tokens):
    words = dict.fromkeys(tokens[:-1])
    columns = {word: i for i, word in enumerate(words)}
    return np.array([columns.get(w, -1) for w in tokens], dtype=np.int32), len(words)


def blank(n):
    return np.full((n, 62), -1, dtype=np.int32)


class Addresses(TestCase):
    def setUp(self):
        self.full = np.array([0, 1, 2, 3, 4, 3, 4, 3, 1, 5, 0, 4, 2], dtype=np.int32)
        self.view = mapping(self.full, 6, local=8, n=4)

    def test_local_first_order_and_distinct_final_meanings(self):
        a = self.view
        self.assertEqual(a.width, 5)
        np.testing.assert_array_equal(a.words, [3, 4, 1, 5, 0])
        np.testing.assert_array_equal(a.ordinal, [0, 1, 0, 2, 3, 4, 1, -1])
        np.testing.assert_array_equal(a.local_full, self.full[-8:])
        self.full[:] = -1
        self.assertEqual(a.local_full[-1], 2)
        for v in (a.words, a.ordinal, a.local_full):
            self.assertEqual(v.dtype, np.int32)
            self.assertTrue(v.flags.c_contiguous)
            self.assertFalse(v.flags.writeable)
        for last, expected in ((-1, -1), (0, 4), (1, 2), (2, -1)):
            full = np.array([0, 1, 2, 3, 4, 3, 4, 3, 1, 5, 0, 4, last], dtype=np.int32)
            b = mapping(full, 6, 8, 4)
            np.testing.assert_array_equal(b.words, a.words)
            np.testing.assert_array_equal(b.ordinal[:-1], a.ordinal[:-1])
            self.assertEqual(b.ordinal[-1], expected)
            self.assertEqual(b.local_full[-1], last)

    def test_global_to_local_preserves_interior_and_edge_holes(self):
        ids = blank(4)
        ids[:, [1, 4, 8, 47, 61]] = [0, 1, 2, 3, 4]
        ids[1:, 19] = 5
        expected = blank(4)
        expected[:, [4, 47, 61]] = [2, 0, 1]
        expected[1:, 19] = 3
        expected[2:, 1] = 4
        original = ids.copy()
        out = self.view.select(ids)
        self.assertTrue(out.flags.c_contiguous and out.dtype == np.int32)
        np.testing.assert_array_equal(out, expected)
        np.testing.assert_array_equal(ids, original)
        np.testing.assert_array_equal(self.view.select(blank(4)), blank(4))

    def test_lift_scatter_exact_and_zero_outside_support(self):
        local = np.array(
            [
                [0.25, 0.5, 0.25, 0.0, 0.0],
                [0.5, 0.0, 0.0, 0.5, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0],
                [0.125, 0.25, 0.5, 0.0, 0.125],
            ]
        )
        full = self.view.lift(local)
        self.assertEqual(full.shape, (4, 6))
        self.assertTrue(full.flags.c_contiguous and full.dtype == np.float64)
        np.testing.assert_array_equal(full[:, self.view.words], local)
        np.testing.assert_array_equal(full[:, 2], 0.0)
        np.testing.assert_array_equal(full.sum(axis=1), np.ones(4))
        # A normalized row can still leak mass to the current outcome or later.
        for j, k in ((0, 3), (0, 4), (1, 4)):
            corrupt = local.copy()
            corrupt[j, k] = np.nextafter(0.0, 1.0)
            with self.assertRaises(ValueError):
                self.view.lift(corrupt)

    def test_only_distinct_globally_visible_selected_columns(self):
        for invalid in (-2, 6, 5):
            ids = blank(4)
            ids[0, 61] = invalid
            with self.assertRaises(ValueError):
                self.view.select(ids)
        # Even an ID dropped from the local crop must not be selected twice.
        for duplicate in (2, 4):
            ids = blank(4)
            ids[3, [0, 61]] = duplicate
            with self.assertRaises(ValueError):
                self.view.select(ids)
        for bad in (blank(3), blank(4)[:, :-1], blank(4).astype(np.int64)):
            with self.assertRaises(ValueError):
                self.view.select(bad)

    def test_generated_prefix_mutations_match_direct_prefix_oracle(self):
        rng = np.random.default_rng(42)
        local, n = 31, 12
        tokens = rng.integers(0, 28, size=81).tolist()
        tokens[-n:] = [40, 7, 42, 7, 3, 3, 8, 47, 40, 47, 23, 90]
        full, size = encoded(tokens)
        baseline = mapping(full, size, local, n)
        for j in range(n):
            end = len(tokens) - n + j
            changed = tokens[:end] + [100 + k for k in range(n - j)]
            other, width = encoded(changed)
            altered = mapping(other, width, local, n)
            # The mutation includes the current target. All predictions up to
            # and including this row use only the unchanged accepted history.
            slots = blank(n)
            columns = list(dict.fromkeys(full[:end].tolist()))
            visible = list(dict.fromkeys(full[-local:end].tolist()))
            positions = rng.choice(62, len(columns), replace=False)
            slots[j, positions] = columns
            expected = blank(n)
            for k, word in zip(positions, columns, strict=True):
                if word in visible:
                    expected[j, k] = visible.index(word)
            weights = rng.random(len(visible))
            weights /= weights.sum()
            for a in (baseline, altered):
                np.testing.assert_array_equal(a.words[: len(visible)], visible)
                np.testing.assert_array_equal(a.select(slots), expected)
                masses = np.zeros((n, a.width))
                masses[:, 0] = 1.0
                masses[j, : len(visible)] = weights
                lifted = a.lift(masses)
                want = np.zeros(lifted.shape[1])
                want[visible] = weights
                np.testing.assert_array_equal(lifted[j], want)

    def test_dimensions_and_invalid_ordinals(self):
        for local, n in ((14, 4), (4, 4), (3, 4), (8, 0), (8, True), (8.0, 4)):
            with self.assertRaises(ValueError):
                mapping(self.full, 6, local, n)
        for v in (0, 5, 7, 13, 6.0, True):
            with self.assertRaises(ValueError):
                mapping(self.full, v, 8, 4)
        for bad in (self.full[None], self.full.astype(np.float32)):
            with self.assertRaises(ValueError):
                mapping(bad, 6, 8, 4)
        for pos, word in ((-1, -2), (-1, 6), (0, 1), (2, -1), (3, 6), (9, 4)):
            corrupt = self.full.copy()
            corrupt[pos] = word
            with self.assertRaises(ValueError):
                mapping(corrupt, 6, 8, 4)
        swapped = self.full.copy()
        swapped[[1, 2]] = swapped[[2, 1]]
        with self.assertRaises(ValueError):
            mapping(swapped, 6, 8, 4)

    def test_invalid_probabilities_and_smallest_crop(self):
        a = mapping(np.array([0, -1], np.int32), np.int32(1), 2, 1)
        for bad in (np.nan, np.inf, -0.01, 0.0, 1.01):
            with self.assertRaises(ValueError):
                a.lift(np.array([[bad]]))
        for bad in (np.ones((1, 1), np.float32), np.ones(1), np.ones((2, 1))):
            with self.assertRaises(ValueError):
                a.lift(bad)
        np.testing.assert_array_equal(a.lift(np.ones((1, 1))), [[1.0]])
        self.assertEqual(a.ordinal.tolist(), [0, -1])

    def test_default_full_dimensions_with_maximum_number_of_columns(self):
        # Each observed ID introduces one new column, up to the penultimate ID.
        inputs = np.arange(32768, dtype=np.int32)[::2]
        inputs //= 2
        inputs[-1] = -1
        a = mapping(inputs, 16383)
        self.assertEqual(a.width, 4095)
        np.testing.assert_array_equal(a.words, np.arange(12288, 16383))
        ids = blank(256)
        ids[:, 0] = 123
        ids[:, 61] = np.arange(16127, 16383)
        result = a.select(ids)
        np.testing.assert_array_equal(result[:, 0], -1)
        np.testing.assert_array_equal(result[:, 61], np.arange(3839, 4095))
        probs = np.zeros((256, 4095))
        probs[np.arange(256), result[:, 61]] = 1.0
        lifted = a.lift(probs)
        self.assertEqual(lifted.shape, (256, 16383))
        self.assertEqual(np.count_nonzero(lifted), 256)
        np.testing.assert_array_equal(lifted[np.arange(256), ids[:, 61]], 1.0)

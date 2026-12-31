"""Synthetic-only equivalence with exhaustive, uncached suffix comparison."""

from random import Random
import sys
import unittest

from suffix_cache.index import Index


def scan(tokens, horizon):
    """Read visible slices directly. No ring indexing or posting table."""
    visible = tokens[-horizon:]
    start = len(tokens) - len(visible)
    candidates = []
    for i in range(len(visible) - 1, 3, -1):
        for n in range(min(i, 16), 3, -1):
            if visible[i - n : i] == visible[-n:]:
                candidates.append((start + i, visible[i], n))
                break
        if len(candidates) == 4:
            break
    return tuple(candidates)


class TestIndex(unittest.TestCase):
    def compare_each(self, tokens, horizon):
        index = Index(horizon)
        seen = []
        for token in tokens:
            expected = scan(seen, horizon)
            self.assertEqual(index.lookup(), expected)
            self.assertEqual(index.lookup(), expected)
            self.assertEqual(index.position, len(seen))
            self.assertIsNone(index.append(token))
            seen.append(token)
        self.assertEqual(index.position, len(seen))
        self.assertEqual(index.lookup(), scan(seen, horizon))
        return index

    def test_current_key_has_no_unseen_successor(self):
        index = self.compare_each([0, 1, 2, 3], 16)
        self.assertEqual(index.lookup(), ())
        for x in (0, 1, 2, 3):
            index.append(x)
        self.assertEqual(index.lookup(), ((4, 0, 4),))

    def test_overlaps_cap_and_repeated_successors(self):
        index = self.compare_each([7] * 37, 20)
        self.assertEqual(index.lookup(), tuple((i, 7, 16) for i in range(36, 32, -1)))
        short = self.compare_each([7] * 37, 16)
        self.assertEqual(short.lookup(), ((36, 7, 15), (35, 7, 14), (34, 7, 13), (33, 7, 12)))

    def test_only_newest_four_before_length_filter(self):
        cue = [1, 2, 3, 4]
        tokens = [8, 9] + cue + [41]
        for left, successor in ((0, 42), (9, 43), (0, 44), (0, 45)):
            tokens.extend([left, *cue, successor])
        tokens.extend([8, 9, *cue])
        index = self.compare_each(tokens, 64)
        # The much older six-token match is intentionally absent. The
        # five-token match stays behind both more recent four-token matches.
        self.assertEqual(index.lookup(), ((30, 45, 4), (24, 44, 4), (18, 43, 5), (12, 42, 4)))
        self.assertTrue(all(type(x) is int for row in index.lookup() for x in row))

    def test_exact_expiry_and_truncated_extension(self):
        # Identical final five IDs, but only four of the older five remain
        # visible under the 16-token crop. Expire the key one append later.
        tokens = [9, 1, 2, 3, 4, 0, 6, 7, 8, 10, 11, 12, 9, 1, 2, 3, 4]
        self.assertEqual(self.compare_each(tokens, 17).lookup(), ((5, 0, 5),))
        short = self.compare_each(tokens, 16)
        self.assertEqual(short.lookup(), ((5, 0, 4),))
        short.append(11)
        # The old occurrence expires as the current one gains its successor.
        self.assertEqual(short._postings[(1, 2, 3, 4)], (17,))

    def test_actual_python_hash_collision(self):
        # int hashes reduce modulo this prime. Equal hashes must not mix IDs.
        high = sys.hash_info.modulus + 1
        a, b = (1, 2, 3, 4), (high, 2, 3, 4)
        self.assertEqual(hash(a), hash(b))
        index = self.compare_each([*a, 60, *b, 61, *a], 20)
        self.assertEqual(index.lookup(), ((4, 60, 4),))
        for x in b:
            index.append(x)
        self.assertEqual(index.lookup(), ((9, 61, 4),))

    def test_wrap_and_expiry_against_independent_scan(self):
        rng = Random(732)
        for h in (16, 17, 27, 32, 65):
            with self.subTest(h=h):
                tokens = []
                for _ in range(45):
                    tokens.extend(rng.randrange(3) for _ in range(9))
                    tokens.extend(tokens[-6:])
                self.compare_each(tokens, h)

    def test_bounded_storage_through_key_churn(self):
        h = 19
        index = Index(h)
        stream = list(range(4096)) + [5] * 4096 + list(range(1024))
        for p, token in enumerate(stream):
            index.append(token)
            self.assertEqual(len(index._ring), min(h, p + 1))
            self.assertLessEqual(sum(map(len, index._postings.values())), h - 4)
            if p % 37 == 0:
                expected = {}
                for i in range(p, max(0, p + 1 - h) + 3, -1):
                    key = tuple(stream[i - 4 : i])
                    expected[key] = (*expected.get(key, ()), i)[:4]
                self.assertEqual(index._postings, expected)
        self.assertEqual(index.position, len(stream))

    def test_registered_horizons_across_first_wrap(self):
        for horizon in (4096, 16384, 65536):
            with self.subTest(horizon=horizon):
                index = Index(horizon)
                prefix = [i % 83 for i in range(horizon + 20)]
                for token in prefix[:horizon]:
                    index.append(token)
                for i in range(horizon, len(prefix)):
                    self.assertEqual(index.lookup(), scan(prefix[:i], horizon))
                    index.append(prefix[i])
                self.assertEqual(index.lookup(), scan(prefix, horizon))
                self.assertEqual(index.position, len(prefix))

    def test_suffix_only_and_independent_snapshots(self):
        suffix = [0, 8, 1, 3, 0, 2, 0, 8, 1, 3, 1, 2, 0, 8, 1, 3]
        a = self.compare_each([9] * 11 + suffix, 16)
        b = self.compare_each([2] * 11 + suffix, 16)
        before = a.lookup()
        self.assertTrue(before)
        self.assertEqual(before, b.lookup())
        a.append(23)
        self.assertEqual(b.lookup(), before)
        self.assertEqual(b.position, 27)

    def test_invalid_input_preserves_state(self):
        for bad in (15, -1, 16.0, True, "16", None):
            with self.assertRaises(ValueError):
                Index(bad)
        index = self.compare_each([0] * 19, 16)
        for token in (-1, True, 1.25, "4", None):
            before = index.lookup()
            with self.assertRaises(ValueError):
                index.append(token)
            self.assertEqual(index.lookup(), before)
            self.assertEqual(index.position, 19)


if __name__ == "__main__":
    unittest.main()

"""Synthetic checks for the fixed posting and two-hop evidence budgets."""

import unittest

import numpy as np

from one_index.oracle import direct, select

Q = list(range(1, 17))
A = Q[:6] + [77] * 5 + [50, 51, 52, 53, 54]
B = Q[-2:] + [81] * 14
C = [50, 51, 52, 53] + [82] * 12


def page(*start, pad=111):
    return list(start) + [pad] * (16 - len(start))


class Direct(unittest.TestCase):
    def test_absent_and_fallback(self):
        rows = np.arange(64, dtype=np.int32).reshape(4, 16)
        for i, match in enumerate([(-1, -1), (-1, -1), (0, -1), (1, 0), (2, 1)]):
            for fn in (direct, select):
                result = fn(rows[:i])
                self.assertEqual(result, match)
                self.assertTrue(all(type(p) is int for p in result))

    def test_distinct_page_budget_and_recency(self):
        # The single-token key has only one predecessor, even if another page matches.
        self.assertEqual(direct([page(4), page(4), page(), Q]), (1, 2))
        # Fifteen repeated pair events per page use a single rank.
        self.assertEqual(direct([[4] * 16, [4] * 16, page(), [4] * 16]), (1, 0))

    def test_pair_end_weight_and_final_occurrences(self):
        # Pair at positions 0,1 scores 16 + 17 + 34, beating 20 + 22 + 24.
        self.assertEqual(direct([page(1, 2), page(5, 7, 9), Q]), (0, 1))
        # Only the final (1,2) counts. The later (3,4) wins despite being older.
        self.assertEqual(direct([page(3, 4), page(1, 2), [1, 2] * 7 + [3, 4]]), (0, 1))
        self.assertEqual(direct([page(0), page(1), [1] * 15 + [0]]), (0, 1))

    def test_collision_does_not_create_matching_symbols(self):
        # (131072, 66841) and (1, 2) both map to pair bucket 28785.
        self.assertEqual(direct([page(1, 2), page(131072, 66841), page(), Q]), (0, 2))

        # Two distinct newer colliding pages evict the true pair, while
        # newer unigrams keep the older exact page out of the direct pool.
        collisions = [page(131072, 66841), page(65535, 104876)]
        self.assertEqual(direct([page(1, 2), *collisions, page(1), page(2), Q]), (4, 3))

    def test_invalid_input(self):
        for bad in (np.zeros((2, 15), int), np.zeros((1, 16)), [page(-1)], [page(1 << 18)]):
            with self.assertRaises(ValueError):
                select(bad)


class SecondHop(unittest.TestCase):
    def test_newest_conflict_wins_only_on_equal_support(self):
        different = page(50, 51, 52, 53, 91, pad=83)
        self.assertEqual(direct([A, B, C, different, Q]), (0, 1))
        self.assertEqual(select([A, B, C, different, Q]), (0, 3))
        stronger = page(50, 51, 52, 53, 54, pad=82)
        self.assertEqual(select([A, B, stronger, different, Q]), (0, 2))

    def test_primary_and_secondary_consume_postings(self):
        # This newer decoy has each pair but no supporting trigram.
        fragments = page(50, 51, 90, 51, 52, 90, 52, 53)
        self.assertEqual(select([C, fragments, B, A, Q]), (3, 2))
        self.assertEqual(select([A, B, C, fragments, Q]), (0, 2))
        secondary = page(*Q[-2:], *fragments[:8])
        self.assertEqual(select([A, C, fragments, secondary, Q]), (0, 3))

    def test_last_eight_positions_after_exact_pair_filter(self):
        # Repeated positions fill the budget before deduplication.
        hidden = Q[:4] + [50, 51, 52, 53] + [77] * 8
        self.assertEqual(select([hidden, B, C, Q]), (0, 1))
        early = [50, 51, 52, 53] + Q[:12]
        self.assertEqual(select([early, B, C, Q]), (0, 2))

    def test_both_legs_must_be_distinct_and_stronger_than_secondary(self):
        self.assertEqual(select([A, page(*Q[-4:]), C, Q]), (0, 1))  # S=R=2
        self.assertEqual(select([A, page(*Q[-3:]), C, Q]), (0, 2))  # S=1
        self.assertEqual(select([Q[1:4] + [77] * 9 + C[:4], B, C, Q]), (0, 1))
        self.assertEqual(select([Q[:6] + [50] * 10, B, [50] * 16, Q]), (0, 1))

    def test_distinct_query_trigrams_and_strict_minimum(self):
        query = [3] * 6 + Q[6:]
        repeated = [3] * 6 + A[6:]
        self.assertEqual(direct([repeated, page(16), C, query]), (0, 1))
        self.assertEqual(select([repeated, page(16), C, query]), (0, 1))
        # R=3 would beat S=2, but F=2 caps the strength.
        primary = Q[9:13] + [77] * 7 + A[-5:]
        secondary = page(*Q[:4])
        complete = page(*A[-5:])
        self.assertEqual(select([primary, secondary, complete, Q]), (0, 1))

    def test_internal_query_pair_disqualifies_both_neighboring_trigrams(self):
        query = [51, 52] + Q[2:]
        a = Q[3:9] + A[6:]
        c = page(50, 51, 52, 53, 54)
        rows = [a, page(*Q[-3:], pad=81), c, query]
        self.assertEqual(direct(rows), (0, 1))
        self.assertEqual(select(rows), (0, 1))

    def test_future_isolation_and_immutability(self):
        rows = np.array([A, B, C, Q, A, A, A], dtype=np.uint32)
        saved = rows.copy()
        view = rows[:4]
        self.assertEqual(select(view), (0, 2))
        np.testing.assert_array_equal(rows, saved)
        rows[4:] = 0
        self.assertEqual(select(view), (0, 2))


if __name__ == "__main__":
    unittest.main()

"""Generated external queries, independent scans and interruption controls."""

import unittest

import numpy as np

from backoff_state import EMPTY, empirical
from backoff_state.lookup import scan as short_scan
from copy_path import _winners
from interrupted.index import Index, merge, scan, shift
from suffix_cache.oracle import _scan


N = 12_288
QUERY = np.arange(100, 116, dtype="<u4")


def segment(n, placements):
    words = np.zeros(n, dtype="<u4")
    for p, length in placements:
        words[p-length:p] = QUERY[-length:]
        words[p] = p + 1000
    return words


def scalar(opening, query):
    """Enumerate each eligible successor backwards without sharing any code."""
    words, context = opening.tolist(), query.tolist()
    rows, exact = [[], [], []], []
    for p in reversed(range(1, len(words))):
        if words[p-1] != context[-1]:
            continue
        for k in range(min(16, p), 0, -1):
            if words[p-k:p] == context[-k:]:
                break
        if k >= 4:
            exact.append((p, words[p], k))
            if len(exact) == 4:
                break
        else:
            for row in rows[:k]:
                if len(row) < 4:
                    row.append((p, words[p]))
    return (tuple(exact), EMPTY) if exact else ((), tuple(map(tuple, rows)))


class OpeningTests(unittest.TestCase):
    def check(self, words, query, index):
        expected = scalar(words, query)
        self.assertEqual(scan(words, query), expected)
        result = index.lookup(query)
        self.assertEqual(result, expected)
        _winners(result[0], N)
        empirical(result[1], N)
        return result

    def test_matches_both_frozen_scans_when_query_cannot_introduce_a_posting(self):
        for placements in ([], [(3, 3)], [(4, 4), (70, 16), (N-1, 15)],
                           [(1, 1), (8, 3), (36, 2), (99, 1), (104, 2), (200, 3)]):
            words = segment(N, placements)
            # No match can end in the final opening ID or inside the query.
            self.assertNotIn(QUERY[-1], QUERY[:-1])
            self.assertNotEqual(words[-1], QUERY[-1])
            joined = np.r_[words, QUERY]
            expected = _scan(joined)
            short = EMPTY if expected else short_scan(joined)
            self.assertEqual(self.check(words, QUERY, Index(words)), (expected, short))

    def test_random_coverage_and_prefix_aliases(self):
        rng = np.random.default_rng(4321)
        for vocab in (2, 11, 400, 248070):
            words = rng.integers(vocab, size=N, dtype="<u4")
            index = Index(words)
            for k in range(17):
                p = int(rng.integers(16, N))
                query = rng.integers(vocab, size=16, dtype="<u4")
                if k:
                    query[-k:] = words[p-k:p]
                self.check(words, query, index)

    def test_extension_after_recency_cap_and_evicted_short_keys(self):
        placements = [(4, 4), (31, 16), (128, 5), (1024, 4), (8192, 8), (N-1, 12)]
        words = segment(N, placements)
        # The old long match at 31 cannot displace a newer shorter match.
        # Evicting suffixes at length three must leave length four intact.
        for p in range(9000, 9100, 10):
            words[p-3:p] = QUERY[-3:]
        exact, short = self.check(words, QUERY, Index(words))
        self.assertEqual(exact, tuple((p, p+1000, k) for p, k in placements[:-5:-1]))
        self.assertEqual(short, EMPTY)

    def test_left_and_right_boundaries_without_implicit_successor(self):
        for k in range(1, 17):
            words = segment(N, [(k, k)])
            words[-16:] = QUERY
            exact, short = self.check(words, QUERY, Index(words))
            if k >= 4:
                self.assertEqual(exact, ((k, k+1000, k),))
            else:
                self.assertEqual(short, (((k, k+1000),),)*k + ((),)*(3-k))
        words = np.zeros(N, dtype="<u4")
        words[-16:] = QUERY
        self.assertEqual(self.check(words, QUERY, Index(words)), ((), EMPTY))
        self.assertTrue(_scan(np.r_[words, QUERY]))  # Demonstrate the join artifact.

    def test_immutable_payload_and_exact_cost(self):
        distinct = np.arange(248070-N, 248070, dtype="<u4")[::-1]
        index = Index(distinct)
        self.assertIs(type(index.nbytes), int)
        self.assertEqual(index.nbytes, 4*N + 12*(4*N-10))
        # Exercises ranks >8191, IDs >2**17 and a noncontiguous input.
        query = distinct[:16].copy()
        before = self.check(distinct, query, index)
        distinct[:] = 0
        self.assertEqual(index.lookup(query), before)
        tiny = Index(distinct)
        self.assertEqual(tiny.nbytes, 4*N + 12*4)
        self.check(distinct, distinct[:16], tiny)
        mixed = segment(N, [(160, 16), (320, 16), (4096, 5), (7000, 4)])
        count = sum(len({tuple(mixed[p-k:p]) for p in range(k, N)}) for k in range(1, 5))
        self.assertEqual(Index(mixed).nbytes, 4*N + 12*count)

    def test_rotation_only_changes_values_and_wraps(self):
        for k in (0, 3, 4, 16):
            placements = [(32, k), (N-10, k)] if k else []
            words = segment(N, placements)
            words[32 + N//2] = 202
            words[N//2-10] = 303
            idx = Index(words)
            result = self.check(words, QUERY, idx)
            rotated = idx.rotate(result)
            if k >= 4:
                self.assertEqual(rotated, (((N-10, 303, k), (32, 202, k)), EMPTY))
            elif k:
                self.assertEqual(rotated, ((), (((N-10, 303), (32, 202)),)*3))
            else:
                self.assertEqual(rotated, ((), EMPTY))
            self.assertEqual(idx.lookup(QUERY), result)
            self.assertEqual(idx.rotate(result), rotated)

    def test_merge_newest_per_length_and_complete_gate(self):
        old = Index(segment(N, [(5, 3), (25, 3), (85, 3), (200, 3)])).lookup(QUERY)
        recent = scan(segment(4096, [(2, 2), (10, 3), (4000, 1), (4095, 1)]), QUERY)
        new = shift(recent, N)
        self.assertEqual(merge((old, new)), ((), (
            ((N+4095, 5095), (N+4000, 5000), (N+10, 1010), (N+2, 1002)),
            ((N+10, 1010), (N+2, 1002), (200, 1200), (85, 1085)),
            ((N+10, 1010), (200, 1200), (85, 1085), (25, 1025)))))
        exact = Index(segment(N, [(4, 4), (50, 16), (180, 9)])).lookup(QUERY)
        other = shift(scan(segment(4096, [(4, 4), (4095, 11)]), QUERY), N)
        self.assertEqual(merge((old, other)), other)
        self.assertEqual(merge((exact, new)), exact)
        self.assertEqual(merge((exact, other)), (
            ((N+4095, 5095, 11), (N+4, 1004, 4), (180, 1180, 9), (50, 1050, 16)), EMPTY))
        self.assertEqual(merge(()), ((), EMPTY))
        self.assertEqual(shift(recent, 0), recent)

    def test_no_prefix_extension_or_posting_across_segments(self):
        for length in (2, 4):
            old = np.zeros(N, dtype="<u4")
            old[-(16-length):] = QUERY[:-length]
            recent = segment(4096, [(length, length)])
            combined = np.r_[old, recent, QUERY]
            self.assertEqual(_scan(combined), ((N+length, length+1000, 16),))
            isolated = shift(scan(recent, QUERY), N)
            self.assertEqual(merge((Index(old).lookup(QUERY), isolated)), isolated)
            self.assertNotEqual(isolated[0], _scan(combined))

    def test_reject_invalid_shapes_types_ranges_and_coordinates(self):
        words = segment(N, [(32, 4)])
        idx = Index(words)
        for x in (words, QUERY):
            bad = x.copy()
            bad[-1] = 248070
            for invalid in (x.tolist(), x[None, :], x[:-1], x.astype(">u4"), x.astype("i4"),
                            x.astype("u8"), np.ma.array(x), bad):
                with self.assertRaises(ValueError):
                    Index(invalid) if x is words else idx.lookup(invalid)
                with self.assertRaises(ValueError):
                    scan(invalid, QUERY) if x is words else scan(words, invalid)
        postings = idx.lookup(QUERY)
        for offset in (-1, True, 2., np.int64(3)):
            with self.assertRaises(ValueError):
                shift(postings, offset)
        with self.assertRaises(ValueError):
            idx.rotate(shift(postings, N))
        with self.assertRaises(ValueError):
            merge((shift(postings, N), postings))
        with self.assertRaises(ValueError):
            merge([postings])

"""Generated opening and query cases with a full reverse-scan oracle."""

from collections import Counter
from dataclasses import FrozenInstanceError
from fractions import Fraction
from math import fsum
import unittest

import numpy as np
from numpy.testing import assert_array_equal

from passage_read.index import Index, Read


def scalar(opening, query, rotated):
    """Count memberships over all keys, then score blocks from newest to oldest."""
    keys = [set(map(int, opening[i:i+128])) for i in range(0, len(opening), 256)]
    freq = Counter(w for key in keys for w in key)
    newer, ranked = Counter(), []
    wanted = set(map(int, query))
    for b in reversed(range(len(keys))):
        common = wanted & keys[b]
        score = sum(1048576 // freq[w] for w in common if newer[w] < 4)
        if score:
            ranked.append((b, score))
        newer.update(common)
    ranked.sort(key=lambda pair: -pair[1])  # stable, preserving recency
    best = ranked[:4]
    denominator = sum(score for _, score in best)
    masses = Counter()
    for b, score in best:
        source = (b + len(keys)//2) % len(keys) if rotated else b
        first = 256*source + 128
        for w, count in Counter(map(int, opening[first:first+128])).items():
            masses[w] += Fraction(count*score, 128*denominator)
    return Read(tuple(b for b, _ in best), tuple(s for _, s in best),
                tuple((w, float(masses[w])) for w in sorted(masses)))


class PassageTest(unittest.TestCase):
    def compare(self, index, opening, query):
        intact = index.read(query)
        for rotated in (False, True):
            result = index.read(query, rotated=rotated)
            self.assertEqual(result, scalar(opening, query, rotated))
            self.assertEqual((result.blocks, result.scores), (intact.blocks, intact.scores))
            self.assertTrue(all(type(x) is int for x in result.blocks + result.scores))
            self.assertTrue(all(type(w) is int and type(p) is float and p > 0.
                                for w, p in result.atoms))
            self.assertAlmostEqual(fsum(p for _, p in result.atoms), float(bool(result.blocks)))

    def test_scalar_parity_both_lengths_and_storage(self):
        rng = np.random.default_rng(92812)
        for n in (12288, 258048):
            opening = rng.integers(0, 4207, n, dtype=np.uint32)
            # A ubiquitous ID has many more key occurrences than postings.
            opening[::256] = 248069
            query = np.full(128, 248069, np.uint64)
            index = Index(opening)
            self.assertEqual(index.nbytes, 248070*10 + 2*n)
            count = n//256
            got = index.read(query)
            self.assertEqual(got.blocks, tuple(range(count-1, count-5, -1)))
            self.assertEqual(got.scores, (1048576//count,)*4)
            self.compare(index, opening, query)
            self.compare(index, opening, rng.integers(0, 4700, 128, dtype=np.int32))

    def test_repeated_keys_recency_and_document_frequency(self):
        blocks = np.zeros((48, 256), dtype=np.int64)
        blocks[:, 128:] = np.arange(48)[:, None] + 10
        blocks[[0, 1, 7, 10, 13, 44], :128] = 1
        blocks[0, 0] = 2
        query = np.ones(128, np.uint8)
        index = Index(blocks.ravel())
        self.assertEqual(index.read(query).blocks, (44, 13, 10, 7))
        query[3] = 2
        got = index.read(query)
        self.assertEqual(got.blocks, (0, 44, 13, 10))
        self.assertEqual(got.scores, (1048576,) + (174762,)*3)
        self.assertEqual(index.read(query[::-1]), got)
        self.compare(index, blocks.ravel(), query)
        self.assertNotEqual(got.atoms, index.read(query, rotated=True).atoms)

    def test_full_credit_duplicate_values_and_no_overflow(self):
        blocks = np.zeros((48, 256), np.uint32)
        query = np.arange(1, 129, dtype=np.uint32)
        blocks[0, :128] = query
        blocks[:, 128:] = 248069
        blocks[0, -1] = 0
        index = Index(blocks.ravel())
        expected = Read((0,), (128 * 1048576,), ((0, 1/128), (248069, 127/128)))
        self.assertEqual(index.read(query), expected)
        self.compare(index, blocks.ravel(), query)
        blocks[9, :128] = query
        blocks[47, :1] = 1
        index = Index(blocks.ravel())
        self.compare(index, blocks.ravel(), query)

    def test_all_512_postings_and_atom_addresses_are_distinct(self):
        blocks = np.zeros((1008, 256), np.uint32)
        query = np.arange(1, 129, dtype=np.uint16)
        blocks[-512:, :128] = np.repeat(query, 4)[:, None]
        blocks[:, 128:] = np.arange(1008*128, dtype=np.uint32).reshape(1008, 128)
        index = Index(blocks.ravel())
        result = index.read(query)
        self.assertEqual(result.blocks, (1007, 1006, 1005, 1004))
        self.assertEqual(result.scores, (262144,)*4)
        self.assertEqual(len(result.atoms), 512)
        self.assertTrue(all(p == 1/512 for _, p in result.atoms))
        self.compare(index, blocks.ravel(), query)

    def test_no_key_hit_even_when_values_match(self):
        opening = np.zeros(12288, np.int32)
        opening.reshape(-1, 256)[:, 128:] = 7
        index = Index(opening)
        q = np.full(128, 7, np.int32)
        self.assertEqual(index.read(q), Read((), (), ()))
        self.compare(index, opening, q)

    def test_no_aliases_or_changes_across_queries(self):
        x = np.arange(12288, dtype=np.int32)[::-1]
        q = x[:128].copy()
        before, query = x.copy(), q.copy()
        index = Index(x)
        result = index.read(q)
        assert_array_equal(x, before)
        assert_array_equal(q, query)
        x.fill(0)
        q.fill(0)
        self.assertEqual(index.read(q), Read((), (), ()))
        self.assertEqual(index.read(query), result)
        self.compare(index, before, query)
        with self.assertRaises(FrozenInstanceError):
            result.atoms = ()

    def test_reject_invalid_before_unsigned_narrowing(self):
        index = Index(np.zeros(12288, np.uint32))
        for n, invoke in ((12288, Index), (128, index.read)):
            x = np.zeros(n, np.uint32)
            for bad in (None, x.tolist(), np.ma.array(x), x[:, None], x[:-1], x[:0],
                        x.astype(bool), x.astype(np.float64), x.astype("timedelta64[s]"),
                        np.full(n, -1), np.full(n, 248070), np.full(n, 2**32, np.uint64)):
                self.assertRaises(ValueError, invoke, bad)
        for flag in (None, 0, 1, "false"):
            self.assertRaises(ValueError, index.read, np.zeros(128, np.int32), rotated=flag)

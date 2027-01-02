"""Generated inputs only. All exercised streams have at most 16,384 positions."""

from copy import copy, deepcopy
import pickle
import unittest

import numpy as np

from sketch_index import Index, array_bytes, storage
from sketch_index.reference import Reference, bucket


def generated(n):
    rng = np.random.default_rng(42)
    ids = rng.integers(0, 248070, size=n, dtype=np.uint32)
    keys = rng.bit_generator.random_raw(n)
    second = rng.bit_generator.random_raw(n)
    # Exact repeated prefixes, sparse random hits and heavily occupied semantic buckets.
    for left in range(16, n - 15, 32):
        ids[left:left+16] = ids[:16]
        keys[left:left+8] = keys[:8]
    keys[::7] = 0
    keys[1::7] = 2**64 - 1
    second[::3] = keys[::3]
    return ids, keys, second


class Sketch(unittest.TestCase):
    def same(self, x, y):
        self.assertEqual(x.dtype, y.dtype)
        self.assertEqual(x.shape, y.shape)
        self.assertTrue(np.array_equal(x, y), (x, y))

    def test_independent_scalar_oracle(self):
        ids, keys, second = generated(368)
        ref = Reference()
        words = np.array([0, ids[2], ids[2], ids[17], 248069], np.uint32)
        with Index(len(ids)) as index:
            for t, (word, key, query) in enumerate(zip(ids, keys, second, strict=True)):
                self.same(index.first(key), ref.first(key))
                self.same(index.second(query), ref.second(query))
                self.assertEqual(index.position, t)
                for x, y in zip(index.stats(words), ref.stats(words), strict=True):
                    self.same(x, y)
                ref.append(word, key)
                index.append(word, key)

    def test_prefill_and_both_traces(self):
        ids, keys, second = generated(1280)
        ref = Reference()
        first_rows, second_rows = [], []
        for i, (word, key, query) in enumerate(zip(ids, keys, second, strict=True)):
            if i >= 1024:
                first_rows.append(ref.first(key))
                second_rows.append(ref.second(query))
            ref.append(word, key)
        for extra in (False, True):
            with Index(len(ids)) as index:
                index.extend(ids[:1024], keys[:1024])
                rows = index.trace(ids[1024:], keys[1024:], second[1024:] if extra else None)
                if extra:
                    rows, other = rows
                    self.same(other, np.stack(second_rows))
                self.same(rows, np.stack(first_rows))
                self.assertEqual(index.position, len(ids))
                self.same(index.first(0), ref.first(0))
                self.same(index.second(0), ref.second(0))

    def test_duplicate_addresses_and_first_eligible_positions(self):
        with Index(17) as index:
            for t in range(17):
                for i, row in enumerate(index.first(9)):
                    lo = 2**i if i < 4 else 0
                    expected = list(range(t - 1, max(lo, t - 8) - 1, -1))
                    self.assertEqual(row.tolist(), expected + [-1]*(8 - len(expected)))
                index.append(248069, 9)
            expected = np.arange(16, 8, -1, dtype=np.int32)
            self.same(index.lexical(), np.tile(expected, (4, 1)))
            self.same(index.first(9), np.tile(expected, (8, 1)))
            self.same(index.second(9), np.tile(expected, (4, 1)))
            a, b = index.stats(np.array([248069, 0], np.uint32))
            self.same(a, np.array([17, 0], np.uint32))
            self.same(b, np.array([16, -1], np.int32))

    def test_collisions_pruned_after_eight_recent_postings(self):
        # Single-token keys 20 and 48 collide. Token 0 is a distinct separator.
        self.assertEqual([bucket([w]) for w in (20, 48, 0)], [3937, 3937, 11035])
        for repetitions, expected in ((1, [1]), (7, [1]), (8, [])):
            ids = np.array([20, 0] + [48, 0]*repetitions + [20], np.uint32)
            with Index(len(ids)) as index:
                index.extend(ids, np.zeros(len(ids), np.uint64))
                self.assertEqual(index.first(0)[0].tolist(), expected + [-1]*(8-len(expected)))
                self.same(index.lexical(), index.first(0)[:4])

    def test_lexical_only_matches_oracle_with_unrelated_codes(self):
        ids, keys, queries = generated(368)
        ref = Reference()
        with Index(len(ids)) as a, Index(len(ids)) as b:
            for t, (word, code, query) in enumerate(zip(ids, keys, queries, strict=True)):
                expected = ref.lexical()
                actual = a.lexical()
                self.assertTrue(actual.flags.owndata and actual.flags.c_contiguous)
                self.assertEqual(actual.nbytes, 128)
                self.same(actual, expected)
                self.same(actual, a.first(query)[:4])
                self.same(actual, b.lexical())
                self.assertEqual((a.position, b.position), (t, t))
                actual.fill(999)
                self.same(a.lexical(), expected)
                a.append(word, code)
                b.append(word, ~code)
                ref.append(word, code)
            self.same(a.lexical(), ref.lexical())
            self.same(a.lexical(), b.lexical())
            self.assertEqual(a.position, a.capacity)
        with self.assertRaises(RuntimeError):
            a.lexical()

    def test_every_semantic_bit_and_wrap(self):
        code = 0xAB23456789ABCDEF
        starts = [0, 16, 32, 48, 8, 24, 40, 56]
        with Index(1) as index:
            index.append(0, code)
            for bit in range(64):
                query = code ^ (1 << bit)
                matches = np.concatenate((index.first(query)[4:], index.second(query)))
                expected = [-1 if (bit - start) % 64 < 12 else 0 for start in starts]
                self.assertEqual(matches[:, 0].tolist(), expected)
                self.assertTrue((matches[:, 1:] == -1).all())

    def test_changing_future_and_current_word_preserves_query(self):
        ids, keys, second = generated(256)
        cut = 127
        with Index(256) as a:
            original = a.trace(ids, keys, second)
        ids[cut:] = 6
        keys[cut+1:] = second[cut+1:] = 0
        with Index(256) as b:
            changed = b.trace(ids, keys, second)
        for x, y in zip(original, changed, strict=True):
            self.same(x[:cut+1], y[:cut+1])
            self.assertTrue((y < np.arange(len(y))[:, None, None]).all())
            self.assertFalse(np.array_equal(x[cut+1:], y[cut+1:]))

    def test_second_queries_are_never_inserted(self):
        n = 17
        with Index(n) as index:
            first, second = index.trace(np.zeros(n, np.uint32), np.zeros(n, np.uint64),
                                        np.full(n, 2**64-1, np.uint64))
            self.assertTrue((second == -1).all())
            self.assertTrue((first[0] == -1).all())
            self.assertTrue((index.second(0)[:, 0] == 16).all())

    def test_invalid_chunks_are_atomic(self):
        ids, keys, query = generated(5)
        ids[-1] = 248070
        with Index(8) as index:
            index.append(0, 0)
            before = index.first(0)
            for fn in (
                lambda: index.extend(ids, keys),
                lambda: index.trace(ids, keys, query),
                lambda: index.trace(ids[:-1], keys[:-1], query),
                lambda: index.extend(ids, keys[:4]),
                lambda: index.stats(ids),
                lambda: index.append(-1, 0),
                lambda: index.append(0, 1 << 64),
                lambda: index.first(-1),
            ):
                with self.assertRaises(ValueError):
                    fn()
                self.assertEqual(index.position, 1)
                self.same(index.first(0), before)
            for fn in (
                lambda: index.stats(ids.tolist()),
                lambda: index.stats(ids.byteswap().view(ids.dtype.newbyteorder())),
                lambda: index.stats(np.ma.masked_array(ids)),
                lambda: index.extend(ids.view(np.int32), keys),
                lambda: index.extend(ids, keys.view(np.float64)),
                lambda: index.second(False),
                lambda: index.append(np.bool_(True), 0),
            ):
                with self.assertRaises(TypeError):
                    fn()
            with self.assertRaises(ValueError):
                index.stats(ids[:, None])
            self.assertEqual(index.position, 1)

    def test_independent_results_and_noncontiguous_inputs(self):
        ids, keys, queries = generated(256)
        original = (ids.copy(), keys.copy(), queries.copy())
        # Exercise the copy needed for byte-misaligned uint64 pointers.
        unaligned = np.ndarray(keys.shape, np.uint64, buffer=bytearray(keys.nbytes+1), offset=1)
        unaligned[:] = keys
        unaligned.flags.writeable = False
        with Index(128) as index:
            tables = index.trace(ids[::-2], unaligned[::-2], queries[::-2])
            for v in tables:
                v.fill(-1)
            counts, last = index.stats(ids[::2])
            counts.fill(77)
            last.fill(11)
            for x, y in zip((ids, keys, queries), original, strict=True):
                self.same(x, y)
                x.fill(0)
            ref = Reference()
            for w, k in zip(original[0][::-2], original[1][::-2], strict=True):
                ref.append(w, k)
            self.same(index.first(0), ref.first(0))
            self.same(index.second(0), ref.second(0))
            words = original[0][::2]
            for x, y in zip(index.stats(words), ref.stats(words), strict=True):
                self.same(x, y)

    def test_capacity_formula_and_terminal_access(self):
        # Verify full-capacity arithmetic without processing a 524K stream.
        self.assertEqual(array_bytes(524288), 13_518_896)
        self.assertEqual(storage(), 13_518_920)
        for invalid in (0, -1, 524289, 2**32, True, 5.0):
            with self.assertRaises((TypeError, ValueError)):
                Index(invalid)
        with Index(16_384) as index:
            self.assertEqual(index.capacity, index.max_length)
            ids, keys, query = generated(index.capacity)
            index.extend(ids[:-256], keys[:-256])
            result, more = index.trace(ids[-256:], keys[-256:], query[-256:])
            self.assertEqual(result.shape, (256, 8, 8))
            self.assertEqual(more.shape, (256, 4, 8))
            self.assertEqual(index.position, 16_384)
            self.assertEqual(index.nbytes, storage(16_384))
            self.assertEqual(index.array_bytes, array_bytes(16_384))
            self.assertEqual(index.storage_bytes, index.nbytes)
            for fn in (lambda: index.append(0, 1), lambda: index.trace(ids[:1], keys[:1])):
                with self.assertRaises(ValueError):
                    fn()
            index.extend(ids[:0], keys[:0])
            self.assertEqual(index.trace(ids[:0], keys[:0]).shape, (0, 8, 8))
            self.assertLess(index.first(keys[-1]).max(), index.position)
            self.assertEqual(index.position, 16_384)
            for fn in (copy, deepcopy, pickle.dumps):
                with self.assertRaises(TypeError):
                    fn(index)
        index.close()
        self.assertEqual(index.nbytes, 0)
        for fn in (lambda: index.position, lambda: index.append(0, 0),
                   lambda: index.first(0), lambda: index.second(0), lambda: index.stats(ids)):
            with self.assertRaises(RuntimeError):
                fn()

    def test_evidence_matches_independent_reference_during_both_probes(self):
        ids, keys, second = generated(368)
        ref = Reference()
        with Index(len(ids)) as index:
            for t, (word, key, query) in enumerate(zip(ids, keys, second, strict=True)):
                addresses = np.concatenate((index.first(key), index.second(query))).ravel()
                self.assertEqual(len(addresses), 96)
                result = index.evidence(addresses, key)
                expected = ref.evidence(addresses, key)
                for actual, wanted in zip(result, expected, strict=True):
                    self.same(actual, wanted)
                self.assertEqual(index.position, t)
                index.append(word, key)
                ref.append(word, key)

    def test_current_target_cannot_enter_features_before_acceptance(self):
        # At t=5, p=4 matches four preceding words. Both candidate tokens
        # must see that same evidence and the same committed word counts.
        ids = np.full(5, 7, np.uint32)
        codes = np.arange(5, dtype=np.uint64)
        before = []
        for target in (7, 9):
            with Index(6) as index:
                index.extend(ids, codes)
                pos = index.lexical().ravel()
                self.assertEqual(pos[0], 4)
                words, prior, exact, agreement = index.evidence(pos, 5)
                counts, last = index.stats(words[pos >= 0])
                self.assertEqual((exact[0], counts[0], last[0]), (4, 5, 4))
                before.append((pos, words, prior, exact, agreement, counts, last))
                # Trace returns correct pre-append addresses but moves the cursor.
                traced = index.trace(np.array([target], np.uint32), np.array([5], np.uint64))
                self.same(pos, traced[0, :4].ravel())
                after = index.evidence(pos, 5)[2]
                self.assertEqual(after[0], 4 if target == 7 else 0)
                self.assertEqual(index.stats(words[:1])[0][0], 6 if target == 7 else 5)
                self.assertEqual((exact[0], counts[0], last[0]), (4, 5, 4))
        for x, y in zip(*before, strict=True):
            self.same(x, y)

    def test_evidence_sentinels_endpoints_and_64_bits(self):
        with Index(2) as index:
            for n in (0, 1, 96):
                result = index.evidence(np.full(n, -1, np.int32), 2**64-1)
                for actual, dtype in zip(result, (np.uint32, np.uint64, np.int32, np.int32),
                                         strict=True):
                    self.same(actual, np.zeros(n, dtype))
            with self.assertRaises(ValueError):
                index.evidence(np.array([0], np.int32), 0)
            high = 1 << 63
            index.append(0, high)
            index.append(248069, (1 << 64)-1)
            addresses = np.array([0, 1, -1, 0], np.int32)
            words, prior, exact, agreement = index.evidence(addresses, high)
            self.same(words, np.array([0, 248069, 0, 0], np.uint32))
            self.same(prior, np.array([high, (1 << 64)-1, 0, high], np.uint64))
            self.same(exact, np.zeros(4, np.int32))
            self.same(agreement, np.array([64, 1, 0, 64], np.int32))
            self.assertEqual(index.evidence(addresses, 0)[3].tolist(), [63, 0, 0, 63])
            for i in range(64):
                self.assertEqual(index.evidence(addresses, high ^ (1 << i))[3][0], 63)

    def test_evidence_matching_suffix_bounds_and_earliest_mismatch(self):
        with Index(40) as index:
            index.extend(np.full(40, 5, np.uint32), np.zeros(40, np.uint64))
            addresses = np.array([39, 38, 16, 15, 5, 1, 0, -1, 39], np.int32)
            exact = index.evidence(addresses, 0)[2]
            self.same(exact, np.array([16, 16, 16, 15, 5, 1, 0, 0, 16], np.int32))
        with Index(9) as index:
            ids = np.array([9, 11, 12, 55, 99, 11, 12], np.uint32)
            index.extend(ids, np.zeros(len(ids), np.uint64))
            address = np.array([3], np.int32)
            words, _, before, _ = index.evidence(address, 0)
            self.assertEqual(words[0], 55)
            self.assertEqual(before[0], 2)
            index.append(11, 0)
            self.assertEqual(index.evidence(address, 0)[2][0], 0)
            self.assertEqual(before[0], 2)

    def test_evidence_does_not_confuse_eviction_with_history(self):
        ids = np.array([20, 7] + [48, 6]*8 + [20], np.uint32)
        codes = np.arange(len(ids), dtype=np.uint64)
        with Index(len(ids)) as index:
            index.extend(ids, codes)
            # No earlier match for key 20 survives. Address 1 remains a valid
            # query from another channel, with a longer match than position 3.
            self.assertTrue((index.first(1)[0] == -1).all())
            self.assertEqual(index.first(1)[4, 0], 1)
            pos = np.array([3, 1, 3, -1], np.int32)
            words, prior, exact, agreement = index.evidence(pos, 1)
            self.same(words, np.array([6, 7, 6, 0], np.uint32))
            self.same(prior, np.array([3, 1, 3, 0], np.uint64))
            self.same(exact, np.array([0, 1, 0, 0], np.int32))
            self.same(agreement, np.array([63, 64, 63, 0], np.int32))

    def test_evidence_input_and_output_mutation(self):
        ids, keys, _ = generated(16_384)
        with Index(len(ids)) as index:
            index.extend(ids, keys)
            initial = index.nbytes
            raw = np.ndarray(7, np.int32, buffer=bytearray(29), offset=1)
            raw[:] = [16383, 3, 7, 16382, -1, 8, 0]
            addresses = raw[::-2]
            original = addresses.copy()
            result = index.evidence(addresses, 42)
            self.same(result[0], np.array([ids[0], 0, ids[7], ids[16383]], np.uint32))
            self.same(result[1], np.array([keys[0], 0, keys[7], keys[16383]], np.uint64))
            before = [x.copy() for x in result]
            for item in (ids, keys, raw, *result):
                item.fill(11)
            original.flags.writeable = False
            for a, b in zip(before, index.evidence(original, 42), strict=True):
                self.same(a, b)
            self.assertEqual((index.position, index.nbytes), (16_384, initial))

    def test_evidence_rejects_invalid_queries(self):
        with Index(3) as index:
            index.append(78, 63)
            valid = np.array([0], np.int32)
            for bad in (-2, 1, 2, 3, 2**31-1, -(2**31)):
                with self.assertRaises(ValueError):
                    index.evidence(np.array([0, -1, bad], np.int32), 0)
            for x in (np.zeros(97, np.int32), valid[:, None]):
                with self.assertRaises(ValueError):
                    index.evidence(x, 0)
            for x in ([0], valid.view(np.uint32), valid.astype(np.int64),
                      valid.view(valid.dtype.newbyteorder())):
                with self.assertRaises(TypeError):
                    index.evidence(x, 0)
            for code in (1 << 64, -1, True, np.float64(3)):
                with self.assertRaises((TypeError, ValueError)):
                    index.evidence(valid, code)
            self.assertEqual(index.position, 1)
            self.assertEqual(index.evidence(valid, 63)[3][0], 64)
        with self.assertRaises(RuntimeError):
            index.evidence(valid, 0)

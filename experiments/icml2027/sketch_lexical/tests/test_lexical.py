"""Short generated streams. No long runtime trial or archived inputs."""

from copy import copy
from types import FunctionType
import unittest
from unittest.mock import patch

import numpy as np

import sketch_index as original
from sketch_index.reference import Reference, bucket
import sketch_lexical as lex
from sketch_trial.addresses import lookup


def zeros(n):
    return np.broadcast_to(np.uint64(0), (n,))


def generated(n):
    ids = np.random.default_rng(42).integers(0, 248070, n, dtype=np.uint32)
    ids[1::2] = 9
    ids[22:60] = 248069
    ids[80:110] = ids[20:50]
    return ids


class Lexical(unittest.TestCase):
    def same(self, a, b):
        self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
        np.testing.assert_array_equal(a, b)

    def test_every_prefix(self):
        stream = generated(136)
        ref = Reference()
        ask = np.array([0, 248069, 9, 9, stream[0]], np.uint32)
        with lex.Index(len(stream)) as a, original.Index(len(stream)) as b:
            for t, word in enumerate(stream):
                self.assertEqual(a.position, t)
                got = a.lexical()
                self.same(got, b.lexical())
                self.same(got, ref.lexical())
                self.assertTrue(np.all(got < t))
                pos = np.r_[got.ravel(), np.int32(t-1)]
                for outputs in ((a.evidence(pos, 0), b.evidence(pos, 0), ref.evidence(pos, 0)),
                                (a.stats(ask), b.stats(ask), ref.stats(ask))):
                    for value, full, expected in zip(*outputs, strict=True):
                        self.same(value, full)
                        self.same(value, expected)
                a.append(word, np.uint64(0))
                b.append(word, 0)
                ref.append(word, 0)

    def test_mode_l_and_suffix_edits(self):
        # Rebind only this function's Index global, leaving the frozen module intact.
        compact = FunctionType(lookup.__code__, dict(lookup.__globals__, Index=lex.Index),
                               lookup.__name__, lookup.__defaults__)
        words = generated(384)
        top = np.tile(np.arange(16, dtype=np.uint32), (256, 1))
        lp = -np.tile(np.arange(3, 19, dtype=np.float64), (256, 1))
        trace = dict(top_id=top, top_lp=lp, pred=top[:, 0], high=lp[:, 0])
        full = lookup(words, zeros(len(words)), trace, "L")
        small = compact(words, zeros(len(words)), trace, "L")
        edited = words.copy()
        edited[128 + 31:] = 177
        after = compact(edited, zeros(len(words)), trace, "L")
        for k in ("ids", "positions", "lengths", "agreement", "counts", "last", "leading", "leading_lp"):
            self.same(getattr(small, k), getattr(full, k))
            self.same(getattr(small, k)[:32], getattr(after, k)[:32])
        self.assertFalse(small.agreement.any())
        self.assertEqual(small.cap, lex.storage(len(words)))
        self.assertEqual(full.cap - small.cap, 8 * len(words) + 1048584)

    def test_collision_filter_and_eviction(self):
        # A colliding key uses one slot even when the suffix itself is different.
        self.assertEqual(bucket([20]), bucket([48]))
        for count in (7, 8):
            ids = np.array([20, 0] + [48, 0] * count + [20], np.uint32)
            with lex.Index(len(ids)) as a:
                a.extend(ids, zeros(len(ids)))
                valid = [1] if count == 7 else []
                self.assertEqual(a.lexical()[0].tolist(), valid + [-1] * (8 - len(valid)))
                p = np.array([-1, 3, 1, 1], np.int32)
                w, prior, exact, equal = a.evidence(p, 0)
                self.assertEqual(w.tolist(), [0, 0, 0, 0])
                self.assertEqual(prior.tolist(), [0, 0, 0, 0])
                self.assertEqual(exact.tolist(), [0, 0, 1, 1])
                self.assertEqual(equal.tolist(), [0, 64, 64, 64])

    def test_capacity_storage_and_independent_results(self):
        self.assertEqual(lex.storage(524288), 8276032)
        self.assertEqual(original.storage(524288) - lex.storage(524288), 5242888)
        for bad in (0, -1, 524289, True, 3.5):
            with self.assertRaises((TypeError, ValueError)):
                lex.Index(bad)
        with lex.Index(40) as a:
            self.assertEqual(a.nbytes, lex.storage(40))
            self.assertFalse(any(hasattr(a, name) for name in ("first", "second", "trace")))
            ids = np.full(80, 7, np.uint32)[::2]
            a.extend(ids[:17], zeros(17))
            a.extend(ids[17:], zeros(23))
            ids.fill(9)
            slots = a.lexical()
            self.assertEqual(slots.tolist(), [list(range(39, 31, -1))] * 4)
            slots.fill(-1)
            self.assertEqual(a.lexical()[0, 0], 39)
            p = np.array([39, 16, 15, 1, 0, -1], np.int32)
            self.assertEqual(a.evidence(p, 0)[2].tolist(), [16, 16, 15, 1, 0, 0])
            with self.assertRaises(ValueError):
                a.append(7, 0)
            self.assertEqual(a.position, 40)
            with self.assertRaises(TypeError):
                copy(a)
        self.assertEqual(a.nbytes, 0)
        a.close()
        with self.assertRaises(RuntimeError):
            a.lexical()

    def test_rejection_is_atomic(self):
        ids = np.array([1, 2, 3], np.uint32)
        z = np.zeros(3, np.uint64)
        with lex.Index(4) as a:
            a.append(0, 0)
            for bad in (True, -1, 1, np.uint64(1 << 63), 0.):
                with self.assertRaises((ValueError, TypeError)):
                    a.append(3, bad)
                with self.assertRaises((ValueError, TypeError)):
                    a.evidence(np.array([0], np.int32), bad)
            for words, codes in ((ids, z[:1]), (ids, z[:, None]), (ids, z.astype(np.int64)),
                                 (ids, np.ma.array(z)), (ids, np.array([0, 0, 1], np.uint64)),
                                 (ids.astype(np.int32), z), (np.array([0, 1, 248070], np.uint32), z),
                                 (np.ones(4, np.uint32), zeros(4))):
                with self.assertRaises((ValueError, TypeError)):
                    a.extend(words, codes)
                self.assertEqual(a.position, 1)
            for p in ([-2], [1], [-1] * 97):
                with self.assertRaises(ValueError):
                    a.evidence(np.array(p, np.int32), 0)
            with self.assertRaises(ValueError):
                a.stats(np.array([248070], np.uint32))
            self.assertEqual(a.stats(ids)[0].tolist(), [0, 0, 0])
            a.extend(ids, z)
            self.assertEqual(a.position, 4)

    def test_source_pin(self):
        with patch.object(lex, "CPP_SHA256", "0" * 64), self.assertRaisesRegex(RuntimeError, "source"):
            lex._library.__wrapped__()


if __name__ == "__main__":
    unittest.main()

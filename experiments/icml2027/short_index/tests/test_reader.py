"""Independent visible-prefix searches and exact integration checks on generated IDs."""

from unittest import TestCase
from random import Random

import numpy as np

from backoff_state import EMPTY, START, TARGETS, lookup
from confirmation_training.binding import bind
from copy_path import LIMIT
from short_index import ARRAY_BYTES, Index, built


def direct(ids, left=0):
    return tuple(tuple((p, ids[p]) for p in range(len(ids)-1, left+j-1, -1)
                       if ids[p-j:p] == ids[-j:])[:4] for j in (1, 2, 3))


def arr(ids):
    return np.array(ids, dtype="<u4")


class Short(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = cls.enterClassContext(built())
        cls.single = cls.enterClassContext(built(collisions=True))

    def test_both_hashes_across_prefill_boundary(self):
        rng = Random(42)
        for vocab in (1, 2, 7, 91, LIMIT):
            seq = [rng.randrange(vocab) for _ in range(280)]
            seq[:6] = [0, LIMIT-1, 23, 0, LIMIT-1, 23]
            original = lookup.Index(arr(seq[:24]))
            with self.lib.index(arr(seq[:24])) as a, self.single.index(arr(seq[:24])) as b:
                for i in range(24, 281):
                    expect = direct(seq[:i])
                    self.assertEqual(original.lookup(), expect)
                    self.assertEqual(a.lookup(), expect)
                    self.assertEqual(b.lookup(), expect)
                    left = rng.randrange(i+1)
                    self.assertEqual(a.lookup(left), direct(seq[:i], left))
                    self.assertEqual(b.lookup(left), lookup.crop(expect, left))
                    if i < len(seq):
                        for index in (a, b, original):
                            index.append(seq[i])

    def test_forced_interleaved_collisions(self):
        seq = []
        for i in range(9):
            seq.extend([7, 1, 2, 3, i, LIMIT-1, 1, 2, 3, 200+i, 7, 1 << 17, 2, 3, 100+i])
        seq += [7, 1, 2, 3]
        with self.single.index(arr(seq)) as index:
            for left in range(len(seq)+1):
                self.assertEqual(index.lookup(left), direct(seq, left))
            self.assertEqual([y for _, y in index.lookup()[2]], [208, 8, 207, 7])

    def test_ownership_overlap_and_reset(self):
        ids = arr([0] * 24)[::2]
        with self.lib.index(ids) as r:
            ids[:] = 1
            expect = (((11, 0), (10, 0), (9, 0), (8, 0)),) * 3
            self.assertEqual(r.lookup(), expect)
            self.assertEqual(r.lookup(8), lookup.crop(expect, 8))
            self.assertEqual(r.lookup(12), EMPTY)
            self.assertEqual(r.position, 12)
            r.append(7)
            r.reset(arr([1, 2, 3, 4]))
            self.assertEqual(r.position, 4)
            self.assertEqual(r.lookup(), EMPTY)
            r.append(1)
            self.assertEqual(r.lookup(), (((1, 2),), (), ()))
            ids = arr([4, 5, 6, 4])
            ids.flags.writeable = False
            r.reset(ids)
            self.assertEqual(r.lookup(), (((1, 5),), (), ()))
            bad_align = np.ndarray((4,), dtype="<u4", offset=1, buffer=bytearray(17))
            bad_align[:] = [6, 7, 8, 6]
            r.reset(bad_align)
            self.assertEqual(r.lookup(), (((1, 7),), (), ()))

    def test_errors_are_atomic(self):
        prefix = arr([1, 2, 3, 1])
        with Index(prefix, library=self.lib) as r:
            for value in (True, -1, 2**40, LIMIT, 0., np.uint32(1), None):
                with self.assertRaises(ValueError):
                    r.append(value)
            for value in (5, -1, True, 2**32):
                with self.assertRaises(ValueError):
                    r.lookup(value)
            for x in (prefix.tolist(), prefix[:-1], np.zeros(START+1, "<u4"), prefix[:, None],
                      prefix.astype("<i4"), prefix.astype(">u4"), arr([6, 7, 8, LIMIT])):
                with self.assertRaises(ValueError):
                    r.reset(x)
            self.assertEqual(r.lookup(), direct(prefix.tolist()))
            self.assertEqual(r.position, 4)
            for _ in range(TARGETS):
                r.append(0)
            with self.assertRaises(ValueError):
                r.append(0)
            r.reset(prefix)
            r.append(1)
            self.assertEqual(r.position, 5)
        r.close()
        for fn in (r.lookup, lambda: r.append(1), lambda: r.reset(prefix), lambda: r.position):
            with self.assertRaises(RuntimeError):
                fn()

    def test_private_binding_future_and_closed_gate(self):
        packed = bind(lookup.verified, Index=self.lib.index)
        context = np.arange(113, dtype="<u4") % 7
        accepted = [i % 4 for i in range(TARGETS)]
        gates = [((12, 4, 4),) if i % 9 == 0 else () for i in range(TARGETS)]
        prior = lookup.verified(context, accepted, gates, 73)
        got = packed(context, accepted, gates, 73)
        self.assertEqual(got, prior)
        for i in (0, 2, 63, 255):
            changed = packed(context, accepted[:i]+[200]*(TARGETS-i), gates, 73)
            for row, alt in zip(got, changed):
                self.assertEqual(row[:i+1], alt[:i+1])
        self.assertIs(lookup.verified.__globals__["Index"], lookup.Index)

    def test_highest_positions_and_long_failed_search(self):
        prefix = np.ones(START, "<u4")
        prefix[-1] = LIMIT - 1
        with self.single.index(prefix) as r:
            self.assertEqual(r.lookup(), EMPTY)
            self.assertEqual(ARRAY_BYTES, 8 << 20)
            self.assertEqual(r.storage_bytes, ARRAY_BYTES + 116)
            for _ in range(TARGETS):
                r.append(1)
            self.assertEqual(r.position, 524288)
            self.assertEqual(r.lookup(), (tuple((524287-i, 1) for i in range(4)),)*3)
            self.assertEqual(r.lookup(524284), lookup.crop(r.lookup(), 524284))
            with self.assertRaises(ValueError):
                r.append(2)

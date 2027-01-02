"""Generated storage and prefix equivalence checks for both coordinate systems."""

from copy import copy
import unittest
from unittest.mock import patch

import numpy as np

import sketch_index as full
from sketch_index.reference import bucket
import sketch_lexical as lexical
import sketch_shared as shared


def zeros(n):
    return np.broadcast_to(np.uint64(0), (n,))


class Shared(unittest.TestCase):
    def same(self, a, b):
        self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
        self.assertEqual(a.tobytes(), b.tobytes())

    def check(self, owner, global_ref, local_ref, query, ask):
        g, l = owner.global_view, owner.local_view
        self.assertEqual(g.position, owner.position)
        self.assertEqual(l.position, max(0, owner.position - owner.cut))
        for view, ref, code in ((g, global_ref, 0), (l, local_ref, query)):
            self.assertEqual(view.position, ref.position)
            self.same(view.lexical(), ref.lexical())
            for a, b in zip(view.stats(ask), ref.stats(ask), strict=True):
                self.same(a, b)
            if view is l:
                one, two = l.first(code), l.second(code)
                self.same(one, ref.first(code))
                self.same(two, ref.second(code))
                positions = np.concatenate((one.ravel(), two.ravel()))
            else:
                positions = g.lexical().ravel()
            self.assertTrue(np.all(positions < view.position))
            for p in (positions, np.arange(max(-1, view.position - 72), view.position,
                                           dtype=np.int32)[::-1]):
                for a, b in zip(view.evidence(p, code), ref.evidence(p, code), strict=True):
                    self.same(a, b)

        # Filtering the compacted global result must also reproduce each local row.
        wide, crop = g.lexical(), l.lexical()
        for row, depth in enumerate((1, 2, 4, 8)):
            eligible = [p - owner.cut for p in wide[row] if p >= owner.cut + depth]
            self.assertEqual(crop[row].tolist(), eligible + [-1] * (8 - len(eligible)))

    def test_random_splits_and_all_early_prefixes(self):
        rng = np.random.default_rng(42)
        for total, local in ((1, 1), (72, 72), (57, 1), (125, 88), (298, 97)):
            cut = total - local
            ids = rng.integers(0, 8, total * 2, dtype=np.uint32)[::2]
            ids[::3] = 248069
            codes = rng.bit_generator.random_raw(local * 2)[::2]
            codes[::5] = 0
            codes[1::5] = (1 << 64) - 1
            ask = np.array([0, 1, 2, 3, 4, 5, 6, 7, 7, 248069, 200000], np.uint32)
            with shared.Index(total, local) as a, lexical.Index(total) as g, full.Index(local) as l:
                self.assertEqual(a.cut, cut)
                self.check(a, g, l, 0, ask)
                while a.position < cut:
                    start = a.position
                    chunk = ids[start:min(cut, start + int(rng.integers(1, 14)))]
                    a.extend_past(chunk)
                    g.extend(chunk, zeros(len(chunk)))
                    self.check(a, g, l, int(rng.bit_generator.random_raw()), ask)
                while a.position < total:
                    p = a.position - cut
                    n = 1 if p < 16 else min(local - p, int(rng.integers(1, 12)))
                    chunk = ids[a.position:a.position + n]
                    pre = codes[p:p+n]
                    if n == 1 and p % 2:
                        a.append(chunk[0], pre[0])
                    else:
                        a.extend(chunk, pre)
                    g.extend(chunk, zeros(n))
                    l.extend(chunk, pre)
                    self.check(a, g, l, pre[-1], ask)
                self.check(a, g, l, int(rng.bit_generator.random_raw()), ask)

    def test_suffix_clipping_and_false_matches_at_cut(self):
        # For every depth, a prefix ending one token before the cutoff still
        # matches globally. Local suffix lengths must stop at the boundary.
        with shared.Index(56, 32) as a:
            a.extend_past(np.full(a.cut, 9, np.uint32))
            for n in range(1, 33):
                a.append(9, 123)
                l, g = a.local_view, a.global_view
                for row, depth in enumerate((1, 2, 4, 8)):
                    want = list(range(n - 1, depth - 1, -1))[:8]
                    self.assertEqual(l.lexical()[row].tolist(), want + [-1] * (8 - len(want)))
                    self.assertEqual(g.lexical()[row, 0], a.cut + n - 1)
                pos = np.arange(n, dtype=np.int32)
                self.same(l.evidence(pos, 123)[2], np.minimum(pos, 16))
                self.assertEqual(g.evidence(pos + a.cut, 0)[2].tolist(), [16] * n)

    def test_hash_collision_and_eighth_eviction(self):
        self.assertEqual(bucket([20]), bucket([48]))
        old = np.array([20, 0] * 9 + [20], np.uint32)
        for count in (7, 8):
            ids = np.array([20, 0] + [48, 0] * count + [20], np.uint32)
            total = len(old) + len(ids)
            with shared.Index(total, len(ids)) as a, lexical.Index(total) as g, full.Index(len(ids)) as l:
                a.extend_past(old)
                g.extend(old, zeros(len(old)))
                for word in ids:
                    a.append(word, 17)
                    g.append(word, 0)
                    l.append(word, 17)
                    self.check(a, g, l, 17, old)
                # Nonmatching hash collisions still evict the earlier exact hit.
                want = [1] if count == 7 else []
                self.assertEqual(a.local_view.lexical()[0].tolist(), want + [-1] * (8 - len(want)))

    def test_old_history_and_uncommitted_tail_do_not_change_local_reads(self):
        # Different pasts, identical committed local prefixes, different futures.
        ids = np.full(24, 9, np.uint32)
        codes = np.arange(24, dtype=np.uint64)
        with shared.Index(48, 24) as a, shared.Index(48, 24) as b:
            a.extend_past(ids)
            b.extend_past(np.full(24, 4, np.uint32))
            a.extend(ids[:17], codes[:17])
            ids[17:] = 4
            codes[17:] = 12345
            b.extend(ids[:17], codes[:17])
            # The caller can recycle even the committed buffers after return.
            ids[:17] = 3
            codes[:17] = 777
            left, right = a.local_view, b.local_view
            self.same(left.first(0), right.first(0))
            self.same(left.second(16), right.second(16))
            pos = np.arange(17, dtype=np.int32)
            words, prior, exact, bits = left.evidence(pos, 16)
            self.assertEqual(words.tolist(), [9] * 17)
            self.assertEqual(prior.tolist(), list(range(17)))
            for x, y in zip((words, prior, exact, bits), right.evidence(pos, 16), strict=True):
                self.same(x, y)
            ask = np.array([9, 4, 3], np.uint32)
            self.assertEqual(a.global_view.stats(ask)[0].tolist(), [41, 0, 0])
            self.assertEqual(b.global_view.stats(ask)[0].tolist(), [17, 24, 0])
            for view in (left, right):
                self.assertEqual(view.stats(ask)[0].tolist(), [17, 0, 0])

    def test_native_bytes_and_max_local_count(self):
        for total, local, expected in ((16384, 4096, 7333976), (524288, 4096, 9365592),
                                       (1, 1, 7227494)):
            self.assertEqual(shared.storage(total, local), expected)
            separate = lexical.storage(total) + full.storage(local)
            self.assertEqual(separate - expected, 6178864 + 2 * local)
        with shared.Index(4101, 4096) as a:
            self.assertEqual(a.nbytes, shared.storage(4101, 4096))
            a.extend_past(np.array([4, 1, 1, 1, 1], np.uint32))
            x = np.ones(4096, np.uint32)
            a.extend(x, zeros(len(x)))
            x.fill(4)
            ask = np.array([1, 4], np.uint32)
            self.assertEqual([v.tolist() for v in a.local_view.stats(ask)], [[4096, 0], [4095, -1]])
            self.assertEqual([v.tolist() for v in a.global_view.stats(ask)], [[4100, 1], [4100, 0]])

    def test_validation_and_atomicity(self):
        bad = (ValueError, TypeError)
        for pair in ((0, 0), (1, 2), (5, 0), (10000, 4097), (524289, 1), (True, 1), (3, 2.0)):
            for fn in (shared.Index, shared.storage):
                with self.assertRaises(bad):
                    fn(*pair)
        ids = np.array([1, 2, 3], np.uint32)
        outside = np.array([1, 2, 248070], np.uint32)
        with shared.Index(6, 3) as a:
            g, l = a.global_view, a.local_view
            self.assertFalse(hasattr(g, "first") or hasattr(g, "second"))
            for invalid in (outside, ids.astype(np.int32), ids[:, None], np.arange(4, dtype=np.uint32)):
                with self.assertRaises(bad):
                    a.extend_past(invalid)
            with self.assertRaises(ValueError):
                a.append(1, 0)
            with self.assertRaises(ValueError):
                a.extend(ids, zeros(3))
            self.assertEqual(a.position, 0)
            a.extend_past(ids)
            with self.assertRaises(ValueError):
                a.extend_past(ids[:1])
            for words, codes in ((outside, zeros(3)), (ids, zeros(2)), (ids, zeros(3).astype(np.int64)),
                                 (ids, np.ma.array(zeros(3))), (ids, zeros(3)[:, None])):
                with self.assertRaises(bad):
                    a.extend(words, codes)
            for word, code in ((248070, 1), (1, -1), (1, 1 << 64), (True, 22)):
                with self.assertRaises(bad):
                    a.append(word, code)
            self.assertEqual(a.position, 3)
            self.assertEqual(g.stats(ids)[0].tolist(), [1, 1, 1])
            self.assertEqual(l.stats(ids)[0].tolist(), [0, 0, 0])
            with self.assertRaises(ValueError):
                g.evidence(np.array([0], np.int32), 1)
            for view in (g, l):
                for p in ([-2], [view.position], [-1] * 97):
                    with self.assertRaises(ValueError):
                        view.evidence(np.array(p, np.int32), 0)
                with self.assertRaises(ValueError):
                    view.stats(outside)
            a.extend(ids, zeros(3))
            with self.assertRaises(ValueError):
                a.append(1, 0)
            with self.assertRaises(ValueError):
                a.extend(ids, zeros(3))
            with self.assertRaises(ValueError):
                a.extend_past(ids[:0])
            with self.assertRaises(TypeError):
                copy(a)
            prior = l.first(0)
            prior.fill(17)
            self.assertEqual(l.first(0)[4, 0], 2)
        self.assertEqual(a.nbytes, 0)
        a.close()
        for view in (g, l):
            with self.assertRaises(RuntimeError):
                view.lexical()

    def test_source_pin(self):
        with patch.object(shared, "CPP_SHA256", "0" * 64), self.assertRaisesRegex(RuntimeError, "source"):
            shared._library.__wrapped__()


if __name__ == "__main__":
    unittest.main()

"""Synthetic checks for byte access, ranking and score equivalence."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal, assert_array_max_ulp

from rate_archive import codec
from sparse_keys import route

NAMES = ("S", "C", "P", "Stride", "Recent", "Rotate", "Cascade")


def block(levels, bits):
    edges = (levels[:, 1:] + levels[:, :-1]) * .5
    return codec.Block(bits, edges, levels)


def synthetic():
    rng = np.random.default_rng(159)
    mean = rng.normal(size=640).astype(np.float32)
    axes = np.linalg.qr(rng.normal(size=(640, 480)))[0].astype(np.float32)
    blocks = tuple(block(np.sort(rng.normal(size=(d, 2**bits)), axis=1).astype(np.float32), bits)
                   for d, bits in ((160, 4), (320, 2)))
    book = codec.Book("M", mean, axes, blocks)
    codes = rng.integers(0, 256, size=(96, 160), dtype=np.uint8)
    q = rng.normal(size=(35, 640)).astype(np.float32)
    codes.flags.writeable = q.flags.writeable = False
    return book, codes, q


def dense(book, codes, q):
    # Only this generated oracle reconstructs key vectors. Decode each bit
    # explicitly and use a single dense product per truncated vocabulary.
    stream = np.unpackbits(codes, axis=1, bitorder="little")
    first = stream[:, :640].reshape(len(codes), 160, 4) @ np.array([1, 2, 4, 8])
    last = stream[:, 640:].reshape(len(codes), 320, 2) @ np.array([1, 2])
    coords = np.hstack((book.blocks[0].levels[np.arange(160), first],
                        book.blocks[1].levels[np.arange(320), last])).astype(np.float64)
    result = []
    for d in (128, 160, 480):
        keys = book.mean + coords[:, :d] @ book.axes[:, :d].T
        result.append((q.astype(np.float64) @ keys.T / 640.).astype(np.float32))
    return result


def selection(early, name):
    n = early.shape[1]
    k = 3*n//8 if name == "Cascade" else n//6
    result = []
    for row in early:
        ordered = sorted(range(n), key=lambda i: (-float(row[i]), i))[:k]
        if name == "Stride":
            ordered = list(range(5, n, 6))
        if name == "Recent":
            ordered = list(range(n-k, n))
        if name == "Rotate":
            ordered = [(j + n//2) % n for j in ordered]
        result.append(ordered)
    return np.asarray(result)


def stages(coarse, middle, name):
    first = selection(coarse, name)
    if name != "Cascade":
        return first, first
    last = [sorted(ids.tolist(), key=lambda j: (-float(row[j]), j))[:len(row)//8]
            for ids, row in zip(first, middle, strict=True)]
    return first, np.asarray(last)


def expected(coarse, middle, full, name):
    if name == "C":
        return coarse
    if name == "P":
        return middle
    first, last = stages(coarse, middle, name)
    rows = np.arange(len(full))[:, None]
    merged = coarse.copy()
    merged[rows, first] = middle[rows, first]
    merged[rows, last] = full[rows, last]
    return merged


class Routing(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.book, cls.codes, cls.q = synthetic()
        cls.args = cls.book, cls.codes, cls.q
        cls.coarse = route.scores(*cls.args, "C")
        cls.middle = route.scores(*cls.args, "P")
        cls.full = codec.scores(*cls.args)

    def test_dense_and_bitwise_equivalence(self):
        oracle = dense(*self.args)
        self.assertEqual(route.ARMS, NAMES)
        for name in NAMES:
            with self.subTest(arm=name):
                got = route.scores(*self.args, name)
                self.assertEqual(got.dtype, np.float32)
                self.assertEqual(got.shape, (35, 96))
                exact = expected(self.coarse, self.middle, self.full, name)
                self.assertEqual(got.tobytes(), exact.tobytes())
                assert_array_max_ulp(got, expected(*oracle, name), maxulp=1)

    def test_every_byte_and_table_is_charged(self):
        original_read, original_tables = route._read, route._tables
        for name in NAMES:
            reads, tables = [], []
            def read(codes, start, stop, chosen):
                packet = original_read(codes, start, stop, chosen)
                reads.append((start, stop, chosen, packet.shape))
                return packet
            def table(q, part, count):
                tables.append((len(q), part[1], count))
                return original_tables(q, part, count)
            with self.subTest(arm=name), patch.object(route, "_read", read), \
                 patch.object(route, "_tables", table), \
                 patch.object(codec, "scores", side_effect=AssertionError("full score")), \
                 patch.object(codec, "exact", side_effect=AssertionError("dense expansion")):
                route.scores(*self.args, name)
                total = 0
                for sl in (slice(0, 32), slice(32, 35)):
                    m, n = self.coarse[sl].shape
                    self.assertEqual(tables.pop(0), (m, 0, 64 if name == "C" else 80))
                    end = 80 if name == "P" else 64
                    self.assertEqual(reads.pop(0), (0, end, None, (end, n)))
                    total += m * n * end
                    if name in ("C", "P"):
                        continue
                    self.assertEqual(tables.pop(0), (m, 80, 80))
                    first, last = stages(self.coarse[sl], self.middle[sl], name)
                    for lo, hi, expected_ids in ((64, 80, first), (80, 160, last)):
                        start, stop, ids, shape = reads.pop(0)
                        self.assertEqual((start, stop), (lo, hi))
                        assert_array_equal(ids, expected_ids)
                        self.assertEqual(shape, (hi-lo, *ids.shape))
                        total += (hi-lo) * ids.size
                self.assertEqual(total, self.coarse.size * (64 if name == "C" else 80))
                self.assertFalse(reads or tables)

    def test_slots_and_stable_ties(self):
        e = np.zeros((3, 24), np.float32)
        e[0, ::2] = -0.
        e[1, [5, 8, 12, 17, 18, 23]] = 1.
        e[2] = np.arange(24)
        for name in ("S", "Stride", "Recent", "Rotate", "Cascade"):
            ids = route.slots(e, name)
            self.assertTrue(np.issubdtype(ids.dtype, np.integer))
            assert_array_equal(ids, selection(e, name))
        assert_array_equal(route.slots(e, "S")[1], [5, 8, 12, 17])
        assert_array_equal(route.slots(e, "Rotate")[1], [17, 20, 0, 5])

    @staticmethod
    def directed(mean, first, middle):
        m = np.zeros(640, np.float32)
        m[0] = mean
        a = np.zeros((160, 16), np.float32)
        a[0], a[128] = first, middle
        b = np.full((320, 4), 7., np.float32)
        book = codec.Book("M", m, np.eye(640, 480, dtype=np.float32),
                          (block(a, 4), block(b, 2)))
        q = np.zeros((1, 640), np.float32)
        q[0, [0, 128, 160]] = 1.
        return book, np.zeros((24, 160), np.uint8), q

    def test_normalized_fp32_ties_keep_fp64_sums(self):
        book, codes, q = self.directed(640., np.arange(16) * 1.e-6, -640.)
        codes[1:, 0] = 1
        args = book, codes, q
        assert_array_equal(route.scores(*args, "C"), 1.)
        # The small first-stage difference survives cancellation at byte 64.
        middle = route.scores(*args, "P")
        self.assertGreater(middle[0, 1], 0.)
        full = codec.scores(*args)
        got = route.scores(*args, "S")
        assert_array_equal(got[:, :4], full[:, :4])
        assert_array_equal(got[:, 4:], 1.)

    def test_cascade_second_tie_uses_original_event_order(self):
        args = self.directed(0., np.arange(16), np.arange(16) - 16)
        codes = args[1]
        codes[:9, 0] = np.arange(1, 10)
        codes[:9, 64] = np.arange(15, 6, -1)
        # First stage orders 8..0. All nine are tied after the middle pass.
        early = route.scores(*args, "C")
        assert_array_equal(route.slots(early, "Cascade")[0], np.arange(8, -1, -1))
        got = route.scores(*args, "Cascade")
        assert_array_equal(got[0, :3], np.float32(7/640))
        assert_array_equal(got[0, 3:], 0.)

    def test_history_width_and_query_isolation(self):
        codes = np.tile(self.codes, (128, 1))
        q = self.q[:2].copy()
        args = self.book, codes, q
        early = route.scores(*args, "C")
        assert_array_equal(route.slots(early, "S").shape, (2, 2048))
        assert_array_equal(route.slots(early, "Cascade").shape, (2, 4608))
        got = route.scores(*args, "Cascade")
        mid = route.scores(*args, "P")
        assert_array_equal(got, expected(early, mid, codec.scores(*args), "Cascade"))
        q[1] *= -2
        assert_array_equal(route.scores(*args, "Cascade")[0], got[0])

    def test_reject_malformed_views(self):
        class Sub(np.ndarray):
            pass
        for x in (self.coarse, self.codes, self.q):
            bad = [np.ma.array(x), x.view(Sub), x[:0], x[0], x[:, :-1], x.astype(np.float64)]
            if x is self.codes:
                bad.extend((x[:-1], x.astype(np.int8)))
            else:
                bad.extend((np.full_like(x, np.nan), np.full_like(x, np.inf)))
            for invalid in bad:
                with self.assertRaises(ValueError):
                    if x is self.coarse:
                        route.slots(invalid, "S")
                    elif x is self.codes:
                        route.scores(self.book, invalid, self.q, "S")
                    else:
                        route.scores(self.book, self.codes, invalid, "P")
        for name in ("C", "P", "other", None, 1):
            with self.assertRaises(ValueError):
                route.slots(self.coarse, name)
        with self.assertRaises(ValueError):
            route.scores(*self.args, "M")
        with self.assertRaises(ValueError):
            route.scores(None, self.codes, self.q, "S")

    def test_changing_unread_bytes_cannot_change_scores(self):
        q = self.q[:1]
        early = route.scores(self.book, self.codes, q, "C")
        middle = route.scores(self.book, self.codes, q, "P")
        for name in NAMES:
            with self.subTest(arm=name):
                mask = np.ones(self.codes.shape, bool)
                mask[:, :80 if name == "P" else 64] = False
                if name not in ("C", "P"):
                    first, last = stages(early, middle, name)
                    mask[first[0], 64:80] = False
                    mask[last[0], 80:] = False
                changed = self.codes.copy()
                changed[mask] ^= 255
                expected_reads = len(changed) * (64 if name == "C" else 80)
                self.assertEqual(np.count_nonzero(~mask), expected_reads)
                self.assertEqual(route.scores(self.book, changed, q, name).tobytes(),
                                 route.scores(self.book, self.codes, q, name).tobytes())

"""Generated keys only. Reconstruct dense 640-D vectors solely in the test oracle."""

from dataclasses import replace
from pathlib import Path
from runpy import run_path
import unittest

import numpy as np
from numpy.testing import assert_array_equal, assert_array_max_ulp

from rate_archive import codec


SPECS = {
    "M": ((4, 160), (2, 320)), "D4": ((4, 320),), "D2": ((2, 640),),
    "Raw": ((2, 640),), "H": ((4, 80), (2, 160)),
}


def scalar(values, bits):
    # Direct left insertion and means over the actual bin members.
    x = values.astype(np.float64)
    k = 2 ** bits
    c = np.sort(x).reshape(k, -1)[:, len(x) // (2 * k)].copy()
    for _ in range(16):
        edges = (c[1:] + c[:-1]) / 2
        assignments = np.searchsorted(edges, x, side="left")
        for j in range(k):
            members = x[assignments == j]
            if len(members):
                c[j] = members.mean()
    return ((c[1:] + c[:-1]) / 2).astype(np.float32), c.astype(np.float32)


def unpack(book, packet):
    stream = np.unpackbits(packet, axis=1, bitorder="little")
    start, ids, z = 0, [], []
    for block in book.blocks:
        d, bits = len(block.edges), block.bits
        end = start + d * bits
        index = stream[:, start:end].reshape(len(packet), d, bits) @ (2 ** np.arange(bits))
        ids.append(index)
        z.append(block.levels[np.arange(d), index])
        start = end
    assert start == 8 * packet.shape[1]
    return ids, np.hstack(z)


def dense(book, z, q):
    keys = book.mean + z.astype(np.float64) @ book.axes.T
    return (q.astype(np.float64) @ keys.T / 640).astype(np.float32)


class Codec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7331)
        cls.x = (rng.normal(size=(768, 640)) * np.linspace(.1, 3., 640)
                 + rng.normal(size=640)).astype(np.float32)
        cls.x.flags.writeable = False
        cls.books = codec.fit(cls.x)
        cls.q = rng.normal(size=(35, 640)).astype(np.float32)

    def test_geometry_legacy_axes_and_repeatability(self):
        # Load just the earlier NumPy codec, independent of its reader dependencies.
        legacy = run_path(str(Path(codec.__file__).parents[1] / "dot_code" / "codec.py"))
        old = legacy["fit"](self.x)[1]
        again = codec.fit(self.x)
        self.assertEqual(tuple(self.books), tuple(SPECS))
        for name, b in self.books.items():
            with self.subTest(name=name):
                self.assertEqual(b.name, name)
                self.assertEqual(tuple((g.bits, len(g.edges)) for g in b.blocks), SPECS[name])
                self.assertEqual(codec.BYTES[name], 80 if name == "H" else 160)
                self.assertEqual(b.mean.tobytes(), old.mean.tobytes())
                if name == "Raw":
                    assert_array_equal(b.axes, np.eye(640))
                else:
                    d = b.axes.shape[1]
                    self.assertEqual(b.axes[:, :320].tobytes(), old.axes[:, :d].tobytes())
                    pivot = np.abs(b.axes).argmax(0)
                    self.assertTrue((b.axes[pivot, np.arange(d)] > 0).all())
                copy = again[name]
                self.assertEqual(b.axes.tobytes(), copy.axes.tobytes())
                for x, y in zip(b.blocks, copy.blocks, strict=True):
                    self.assertEqual(x.edges.tobytes(), y.edges.tobytes())
                    self.assertEqual(x.levels.tobytes(), y.levels.tobytes())

    def test_projection_training_and_codes(self):
        for name, book in self.books.items():
            with self.subTest(name=name):
                z = ((self.x.astype(np.float64) - book.mean) @ book.axes.astype(np.float64))
                z = z.astype(np.float32)
                assert_array_equal(codec.projected(book, self.x), z)
                packet = codec.encode(book, self.x)
                self.assertEqual(packet.shape, (len(self.x), codec.BYTES[name]))
                self.assertEqual(packet.dtype, np.uint8)
                ids, _ = unpack(book, packet)
                start = 0
                for block, encoded in zip(book.blocks, ids, strict=True):
                    for j in (0, 1, len(block.edges) - 1):
                        cuts, levels = scalar(z[:, start+j], block.bits)
                        assert_array_equal(block.edges[j], cuts)
                        assert_array_equal(block.levels[j], levels)
                    for j, cuts in enumerate(block.edges):
                        expected = (z[:, start+j, None] > cuts).sum(axis=1)
                        assert_array_equal(encoded[:, j], expected)
                    start += len(block.edges)

    def test_direct_decode_all_byte_values_and_query_tail(self):
        for name, book in self.books.items():
            with self.subTest(name=name):
                packet = (np.arange(256)[:, None] + np.arange(codec.BYTES[name])).astype(np.uint8)
                for codes in (packet[::-1], codec.encode(book, self.x[::7])):
                    _, z = unpack(book, codes)
                    got = codec.scores(book, codes, self.q)
                    self.assertEqual(got.dtype, np.float32)
                    self.assertEqual(got.shape, (35, len(codes)))
                    assert_array_max_ulp(got, dense(book, z, self.q), maxulp=1)
                exact = codec.projected(book, self.x[::5])
                self.assertEqual(exact.shape[1], sum(d for _, d in SPECS[name]))
                assert_array_max_ulp(codec.exact(book, exact, self.q),
                                     dense(book, exact, self.q), maxulp=1)

    def test_edge_ties_and_mixed_block_boundary(self):
        for name in ("H", "M"):
            (_, a), (_, b) = SPECS[name]
            def block(bits, size):
                levels = np.tile(np.arange(2**bits, dtype=np.float32), (size, 1))
                return codec.Block(bits, levels[:, :-1], levels)
            book = codec.Book(name, np.zeros(640, np.float32), np.eye(640, a+b, dtype=np.float32),
                              (block(4, a), block(2, b)))
            x = np.zeros((2, 640), np.float32)
            x[0, :2] = (0, 15)
            x[0, a-2:a+4] = (4, 11, 0, 1, 2, 3)
            x[1, a:a+4] = (3, 2, 1, 0)
            packed = codec.encode(book, x)
            assert_array_equal(packed[:, 0], [240, 0])
            assert_array_equal(packed[:, a//2-1], [180, 0])
            assert_array_equal(packed[:, a//2], [228, 27])
            assert_array_equal(packed[:, a//2+1:], 0)
            assert_array_max_ulp(codec.scores(book, packed, self.q),
                                 dense(book, x[:, :a+b], self.q), maxulp=1)

    def test_rank_320_with_zero_tail_and_empty_bins(self):
        x = self.x.copy()
        x[:, 320:] = 3.
        books = codec.fit(x)
        assert_array_equal(books["D2"].blocks[0].levels[320:], 0.)
        assert_array_equal(books["M"].blocks[-1].edges[160:], 0.)
        assert_array_equal(codec.encode(books["Raw"], x[:2])[:, 80:], 0)
        x[:, 319] = 0.
        with self.assertRaises(ValueError):
            codec.fit(x)
        z = np.repeat([[-2., 0., 4., 1.], [2., 0., -4., 2.]], 16, axis=0).astype(np.float32)
        for bits in (2, 4):
            quant = codec._lloyd(z, bits)
            for j in range(4):
                boundaries, points = scalar(z[:, j], bits)
                assert_array_equal(quant.edges[j], boundaries)
                assert_array_equal(quant.levels[j], points)

    def test_immutable_owned_arrays_and_bad_books(self):
        book = self.books["H"]
        first = book.blocks[0]
        mean, axes, edges, levels = (a.copy() for a in
                                     (book.mean, book.axes, first.edges, first.levels))
        fresh = codec.Block(4, edges, levels)
        other = codec.Book("H", mean, axes, (fresh, book.blocks[1]))
        for src, stored in zip((mean, axes, edges, levels),
                               (other.mean, other.axes, fresh.edges, fresh.levels), strict=True):
            self.assertFalse(np.shares_memory(src, stored))
            with self.assertRaises(ValueError):
                stored.flags.writeable = True
        for change in (dict(name="M"), dict(mean=mean[:-1]), dict(axes=axes * 2),
                       dict(blocks=book.blocks[::-1]), dict(blocks=list(book.blocks))):
            with self.assertRaises(ValueError):
                replace(book, **change)
        for change in (dict(bits=True), dict(bits=8), dict(edges=edges[:, ::-1]),
                       dict(levels=levels.astype(np.float64)), dict(levels=levels * np.nan)):
            with self.assertRaises(ValueError):
                replace(first, **change)
        with self.assertRaises(ValueError):
            replace(self.books["D2"], name="Raw")

    def test_invalid_inputs(self):
        b = self.books["M"]
        c = codec.encode(b, self.x[:8])
        for x in (self.x[:512], self.x[:-1], self.x[:, :-1], self.x.astype(np.float64)):
            with self.assertRaises(ValueError):
                codec.fit(x)
        for q in (self.q[:0], self.q[:, :-1], self.q * np.nan, self.q.astype(np.float64)):
            with self.assertRaises(ValueError):
                codec.encode(b, q)
            with self.assertRaises(ValueError):
                codec.scores(b, c, q)
        for invalid in (c.astype(np.int8), c[:0], c[:, :80], c[0], None):
            with self.assertRaises(ValueError):
                codec.scores(b, invalid, self.q)
        with self.assertRaises(ValueError):
            codec.exact(b, self.x, self.q)

    def test_projection_chunk_tail_and_prefix_isolation(self):
        x = np.tile(self.x, (3, 1))[:2049]
        for name in ("M", "H", "Raw"):
            book = self.books[name]
            code = codec.encode(book, x)
            assert_array_equal(code[:768], code[768:1536])
            assert_array_equal(code[-1], code[2048 % 768])
            changed = x.copy()
            changed[2033:] *= -1
            edit = codec.encode(book, changed)
            assert_array_equal(code[:2033], edit[:2033])
            self.assertTrue(np.any(code[2033:] != edit[2033:]))

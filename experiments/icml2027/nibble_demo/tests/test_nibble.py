"""Synthetic checks of both approximate M paths and the exact unpacked tile."""

import ctypes as ct
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import nibble_demo
from nibble_demo import Engine, Packed
from rate_archive import codec


def synthetic_book(name="M"):
    rng = np.random.default_rng(831)
    blocks = []
    for bits, d in ((4, 160), (2, 320)):
        if name == "H":
            d //= 2
        levels = np.sort(rng.standard_normal((d, 2**bits), dtype=np.float32))
        mid = .5 * (levels[:, 1:] + levels[:, :-1])
        blocks.append(codec.Block(bits, mid, levels))
    axes = np.eye(640, sum(len(b.edges) for b in blocks), dtype=np.float32)
    return codec.Book(name, rng.standard_normal(640, dtype=np.float32), axes, tuple(blocks))


def independent(book, codes):
    """Recover every coordinate using explicit byte offsets and shifts."""
    result = []
    for d in range(480):
        first = d < 160
        bits, byte, j = (4, 0, d) if first else (2, 80, d - 160)
        offset, inner = divmod(j, 8//bits)
        ids = (codes[:, byte + offset] >> (bits*inner)) & ((1 << bits)-1)
        result.append(book.blocks[0 if first else 1].levels[j, ids])
    return np.stack(result)


class NibbleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine().__enter__()
        cls.addClassCleanup(cls.engine.__exit__, None, None, None)
        cls.book = synthetic_book()
        cls.codes = (np.arange(513)[:, None] + 11 * np.arange(160)).astype(np.uint8)
        cls.q = np.random.default_rng(88).standard_normal((258, 640), dtype=np.float32)
        cls.q.setflags(write=False)
        cls.codes.setflags(write=False)

    def test_transpose_and_padding_are_owned(self):
        for n in (1, 63, 64, 65, 257):
            src = self.codes[:n].copy()
            packed = Packed(src)
            src.fill(0)
            self.assertEqual(packed.nbytes, 160*64*((n+63)//64))
            got = packed._data.transpose(0, 2, 1).reshape(-1, 160)
            assert_array_equal(got[:n], self.codes[:n])
            assert_array_equal(got[n:], 0)
            with self.assertRaises(ValueError):
                packed._data.setflags(write=True)

    def test_every_byte_value_decodes_exactly(self):
        packet = self.codes[:256, ::-1]
        p = Packed(packet)
        high, low = (b.levels for b in self.book.blocks)
        z = np.empty((480, 256), np.float32)
        result = self.engine._lib.nibble_tile(256, p._data, p.nbytes, high, low, z, z.nbytes)
        self.assertEqual(result, 0)
        assert_array_equal(z.view(np.uint32), independent(self.book, packet).view(np.uint32))

    def test_one_hot_queries_hit_both_sides_of_mixed_boundary(self):
        packet = self.codes[:256]
        packed = Packed(packet)
        keys = independent(self.book, packet)
        q = np.zeros((1, 640), np.float32)
        for j in (0, 1, 2, 158, 159, 160, 161, 162, 163, 476, 477, 478, 479, 600):
            q.fill(0)
            q[0, j] = 1.
            want = (self.book.mean[j] + (keys[j] if j < 480 else 0.)) / 640
            got = self.engine.scores(self.book, packed, q)
            assert_allclose(got[0], want, atol=2.e-9, rtol=0.)

    def test_shape_matched_frozen_score_error_on_generated_inputs(self):
        for n, m in ((1, 1), (63, 2), (64, 32), (65, 33), (513, 1), (513, 258)):
            with self.subTest(n=n, m=m):
                packet = self.codes[:n][::-1]
                q = self.q[:m, ::-1]
                want = codec.scores(self.book, packet, q)
                got = self.engine.scores(self.book, Packed(packet), q, tile=128)
                self.assertEqual(got.shape, (m, n))
                self.assertEqual(got.dtype, np.float32)
                assert_allclose(got, want, atol=2.e-6, rtol=0.)

    def test_encoded_keys_and_tiles(self):
        packet = codec.encode(self.book, self.q)
        p = Packed(packet)
        q = np.asfortranarray(self.q[:7])
        want = codec.scores(self.book, packet, q)
        for tile in (64, 192, 512, 4096):
            assert_allclose(self.engine.scores(self.book, p, q, tile=tile), want,
                            atol=2.e-6, rtol=0.)

    def test_input_contract(self):
        x, q = self.codes[:1], self.q[:1]
        p = Packed(x)
        for bad in (None, x[:0], x[0], x[:, :-1], x.astype(np.int8), np.ma.array(x)):
            with self.assertRaises(ValueError):
                Packed(bad)
        for bad in (None, q[0], q[:0], q[:, :-1], q.astype(np.float64),
                    np.full_like(q, np.inf), np.ma.array(q)):
            with self.assertRaises(ValueError):
                self.engine.scores(self.book, p, bad)
        for tile in (-64, 0, 63, 4097, True, 128.):
            with self.assertRaises(ValueError):
                self.engine.scores(self.book, p, q, tile=tile)
        with self.assertRaises(ValueError):
            self.engine.scores(synthetic_book("H"), p, q)
        with self.assertRaises(ValueError):
            self.engine.scores(self.book, x, q)
        with self.assertRaises(RuntimeError):
            Engine().scores(self.book, p, q)

    def test_native_shape_guards_and_cleanup(self):
        lib = self.engine._lib
        self.assertFalse(Path(lib._name).parent.exists())
        p = Packed(self.codes[:64])
        high, low = (b.levels for b in self.book.blocks)
        z = np.empty((480, 64), np.float32)
        for n, nbytes, out in ((0, 0, 0), (63, 63*160, 63*480*4), (64, p.nbytes+1, z.nbytes),
                               (64, p.nbytes, z.nbytes-1), (ct.c_size_t(-1).value, 0, 0)):
            self.assertNotEqual(lib.nibble_tile(n, p._data, nbytes, high, low, z, out), 0)
        direction = np.zeros((1, 480), np.float32)
        scores = np.ones((1, 64), np.float32)
        self.assertNotEqual(lib.nibble_one(64, p._data, p.nbytes, high, low, direction,
                                            0., scores, scores.nbytes-1), 0)
        assert_array_equal(scores, 1.)
        with self.assertRaises(ct.ArgumentError):
            lib.nibble_tile(64, p._data, p.nbytes, high[:, :-1], low, z, z.nbytes)
        with patch.object(nibble_demo, "CPP_SHA256", ""), patch.object(nibble_demo, "run") as gpp:
            with self.assertRaises(RuntimeError):
                Engine().__enter__()
            gpp.assert_not_called()

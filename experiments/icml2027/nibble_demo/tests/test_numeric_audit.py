"""Generated arithmetic and dispatch checks for the approximate CPU operation."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from archive_read import dot
from nibble_demo import Engine, Packed
from rate_archive import codec
from rate_kernel.measure import direct


def _book(high, low, mean=None, axes=None):
    def block(bits, levels):
        edges = (levels[:, :-1] + levels[:, 1:]) * .5
        return codec.Block(bits, edges, levels)

    if mean is None:
        mean = np.zeros(640, np.float32)
    if axes is None:
        axes = np.eye(640, 480, dtype=np.float32)
    return codec.Book("M", mean, axes, (block(4, high), block(2, low)))


def _mixed_book(rng):
    # Exactly representable orthonormal 4 by 4 blocks. Permute the columns
    # across the 4-bit and 2-bit groups and omit a different subset of axes.
    h = np.ones((4, 4), np.float32) * .5 - np.eye(4, dtype=np.float32)
    axes = np.kron(np.eye(160, dtype=np.float32), h)[:, rng.permutation(640)[:480]]
    mean = rng.standard_normal(640, dtype=np.float32)
    high = np.sort(rng.standard_normal((160, 16), dtype=np.float32))
    low = np.sort(rng.standard_normal((320, 4), dtype=np.float32))
    return _book(high, low, mean, axes)


def _decode(book, codes):
    bits = np.unpackbits(codes, axis=1, bitorder="little")
    out = []
    for b, part in zip(book.blocks, np.split(bits, [640], axis=1), strict=True):
        digits = part.reshape(len(codes), -1, b.bits)
        ids = digits @ (1 << np.arange(b.bits))
        out.append(b.levels[np.arange(len(b.levels)), ids])
    return np.concatenate(out, axis=1)


def _one(book, decoded, query):
    """Simulate all four FP32 streams, independently of lookup table construction."""
    v = query.astype(np.float64)
    weights = ((v @ book.axes.astype(np.float64))/640).astype(np.float32)
    bias = np.float32((v @ book.mean.astype(np.float64))[0]/640)
    products = decoded * weights
    low = products[:, 160::2] + products[:, 161::2]
    contributions = np.column_stack((products[:, :160], low))
    streams = np.zeros((len(decoded), 4), np.float32)
    for start in range(0, 320, 4):
        streams += contributions[:, start:start+4]
    a, b, c, d = streams.T
    return ((a + b) + (c + d) + bias)[None, :]


class NumericAudit(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine().__enter__()
        cls.addClassCleanup(cls.engine.__exit__, None, None, None)
        rng = np.random.default_rng(4401)
        cls.book = _mixed_book(rng)
        cls.codes = rng.integers(256, size=(513, 160), dtype=np.uint8)
        cls.q = rng.standard_normal((258, 640), dtype=np.float32)

    def test_single_stream_order_bit_for_bit_with_mixed_axes(self):
        for n, row in ((1, 0), (63, 1), (64, 18), (65, 80), (513, 169)):
            codes = self.codes[:n, ::-1]
            q = self.q[row:row+1, ::-1]
            expected = _one(self.book, _decode(self.book, codes), q)
            got = self.engine.scores(self.book, Packed(codes), q)
            assert_array_equal(got.view(np.uint32), expected.view(np.uint32))

    def test_one_projection_per_request_and_exact_batch_tiles(self):
        codes = self.codes[:385][::-1]
        packed = Packed(codes)
        padded = np.zeros((448, 160), np.uint8)
        padded[:len(codes)] = codes
        keys = _decode(self.book, padded)
        lib, project = self.engine._lib, codec._query
        calls = []

        def single(n, *args):
            calls.append(("single", n))
            return lib.nibble_one(n, *args)

        def tile(n, data, size, high, low, out, nbytes):
            start = sum(m for name, m in calls if name == "tile")
            calls.append(("tile", n))
            status = lib.nibble_tile(n, data, size, high, low, out, nbytes)
            self.assertEqual(status, 0)
            assert_array_equal(out.view(np.uint32), keys[start:start+n].T.view(np.uint32))
            return status

        def projection(book, query):
            calls.append(("projection", len(query)))
            return project(book, query)

        proxy = SimpleNamespace(nibble_one=single, nibble_tile=tile)
        for rows in (1, 2, 258):
            q = self.q[:rows]
            calls.clear()
            with patch.object(self.engine, "_lib", proxy), patch.object(codec, "_query", projection):
                got = self.engine.scores(self.book, packed, q, tile=192)
            route = [("single", 448)] if rows == 1 else [("tile", n) for n in (192, 192, 64)]
            self.assertEqual(calls, [("projection", rows), *route])
            self.assertEqual(got.shape, (rows, len(codes)))
            reconstructed = keys[:len(codes)].astype(np.float64) @ self.book.axes.T + self.book.mean
            exact = q.astype(np.float64) @ reconstructed.T / 640
            assert_allclose(got, exact, atol=1.e-6, rtol=0.)

    def test_full_generated_geometry_and_typed_storage(self):
        codes = np.random.default_rng(774).integers(256, size=(12288, 160), dtype=np.uint8)
        packed = Packed(codes)
        self.assertEqual(packed.nbytes, 1_966_080)
        book = self.book
        tables = sum(b.edges.nbytes + b.levels.nbytes for b in book.blocks)
        self.assertEqual(book.axes.nbytes + book.mean.nbytes + tables, 1_260_160)
        lib = self.engine._lib
        tiles = []

        def tile(n, data, size, high, low, out, nbytes):
            tiles.append((n, size, nbytes, out.base.nbytes, id(out.base)))
            return lib.nibble_tile(n, data, size, high, low, out, nbytes)

        with patch.object(self.engine, "_lib", SimpleNamespace(nibble_tile=tile)):
            got = self.engine.scores(book, packed, self.q)
        self.assertEqual(got.shape, (258, 12288))
        self.assertEqual(got.nbytes, 12_681_216)
        self.assertEqual(len(tiles), 24)
        self.assertEqual(set(tiles), {(512, 160*512, 480*512*4, 985_088, tiles[0][-1])})
        # Keep all 258 queries together, including the auxiliary rows.
        sample = [0, 63, 64, 511, 512, 513, 6143, 6144, 12287]
        exact = codec.scores(book, codes[sample], self.q)
        assert_allclose(got[:, sample], exact, atol=1.e-6, rtol=0.)

    def test_warm_dense_control_matches_identity_gather_per_shape(self):
        scaled = self.q[::3] / np.float32(np.sqrt(640))
        ids = np.arange(len(scaled))
        for query in (self.q[2:3], self.q):
            expected = dot(query/np.float32(np.sqrt(640)), scaled, ids)
            assert_array_equal(direct(scaled, query).view(np.uint32), expected.view(np.uint32))

    def test_small_score_error_can_reverse_a_strict_winner(self):
        # Stream zero sees 1, 2**-25, -1 in that order before scaling.
        # The middle term is lost in FP32. The competitor uses stream one.
        high = np.zeros((160, 16), np.float32)
        high[0, 1:] = 1.
        high[1, 1:] = 2.**-26
        high[4, 1:] = 2.**-25
        high[8, 0] = -1.
        book = _book(high, np.zeros((320, 4), np.float32))
        keys = np.zeros((2, 640), np.float32)
        keys[0, [0, 4, 8]] = (1., 2.**-25, -1.)
        keys[1, 1] = 2.**-26
        q = np.full((1, 640), 1.25, np.float32)
        codes = codec.encode(book, keys)
        reference = codec.scores(book, codes, q)
        got = self.engine.scores(book, Packed(codes), q)
        assert_array_equal(reference, [[2.**-34, 2.**-35]])
        assert_array_equal(got, [[0., 2.**-35]])
        self.assertNotEqual(got.argmax(), reference.argmax())

    def test_generated_absolute_error_is_not_a_uniform_bound(self):
        def levels(rows, columns):
            return np.tile(np.linspace(-3.29, 3.29, columns, dtype=np.float32), (rows, 1))

        book = _book(levels(160, 16), levels(320, 4))
        q = np.ones((1, 640), np.float32)
        codes = codec.encode(book, np.full_like(q, 3.29))
        assert_array_equal(codes, 255)
        exact = codec.scores(book, codes, q)
        got = self.engine.scores(book, Packed(codes), q)
        assert_array_equal(got, _one(book, _decode(book, codes), q))
        self.assertLess(abs(exact.item()), 2.5)
        self.assertGreater(abs(got.item() - exact.item()), 2.e-6)

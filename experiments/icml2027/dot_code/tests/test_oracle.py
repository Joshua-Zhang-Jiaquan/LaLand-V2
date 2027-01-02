"""Generated dot-code checks by direct SVD, order statistics and dense reconstruction."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_array_max_ulp

from dot_code import codec


def _unpack(packed, bits):
    # Interpret the whole bit stream in little-endian order, independent of byte tables.
    stream = np.unpackbits(packed, axis=1, bitorder="little")
    return stream.reshape(len(packed), 320 // bits, bits) @ (2 ** np.arange(bits))


def _dense(book, z, q, scale=1.):
    # Only this synthetic oracle expands keys to the full 640 dimensions.
    keys = book.mean + scale * (z.astype(np.float64) @ book.axes.T)
    return (q.astype(np.float64) @ keys.T / 640.).astype(np.float32)


class DotOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(934)
        # Unequal variances, nonzero offset and well-separated principal directions.
        cls.x = (rng.standard_normal((768, 640)) * np.linspace(.25, 2., 640)
                 + rng.standard_normal(640)).astype(np.float32)
        cls.books = codec.fit(cls.x)

    def test_pca_and_stored_projection(self):
        self.assertEqual(set(self.books), {1, 2, 4, 8})
        mean = self.x.mean(0, dtype=np.float64)
        _, _, vt = np.linalg.svd(self.x - mean, full_matrices=False)
        axes = vt[:320].T
        for v in axes.T:
            if v[np.abs(v).argmax()] < 0:
                v *= -1
        for bits, book in self.books.items():
            with self.subTest(bits=bits):
                d = 320 // bits
                self.assertEqual(book.bits, bits)
                for a in (book.mean, book.axes, book.edges, book.levels):
                    self.assertEqual(a.dtype, np.float32)
                assert_array_equal(book.mean, mean.astype(np.float32))
                assert_allclose(book.axes, axes[:, :d], atol=3.e-8, rtol=0.)
                self.assertTrue(np.all(book.axes[np.abs(book.axes).argmax(0), np.arange(d)] > 0))
                # Projection uses the stored parameters, never the pre-rounding PCA basis.
                actual = codec.projected(book, self.x)
                self.assertEqual(actual.dtype, np.float32)
                expected = (self.x.astype(np.float64) - book.mean) @ book.axes
                assert_array_max_ulp(actual, expected.astype(np.float32), maxulp=1)

    def test_balanced_groups_and_wire_order(self):
        for bits, book in self.books.items():
            with self.subTest(bits=bits):
                z = codec.projected(book, self.x)
                n, d = z.shape
                bins = 2 ** bits
                # This fixture has no ties at a split. Its sorted equal-size groups
                # give the code and centroid without consulting the codec's cuts.
                groups = np.sort(z, axis=0).astype(np.float64).reshape(bins, n // bins, d)
                edges = ((groups[:-1, -1] + groups[1:, 0]) / 2.).astype(np.float32)
                self.assertTrue(np.all((groups[:-1, -1] <= edges) & (edges < groups[1:, 0])))
                levels = groups.mean(1).astype(np.float32)
                assert_array_equal(book.edges, edges.T)
                assert_array_equal(book.levels, levels.T)
                ranks = z.argsort(0).argsort(0)
                indices = ranks // (n // bins)
                packed = codec.encode(book, self.x)
                self.assertEqual(packed.shape, (n, 40))
                self.assertEqual(packed.dtype, np.uint8)
                assert_array_equal(_unpack(packed, bits), indices)
                restored = levels[indices, np.arange(d)]
                v = z.astype(np.float64).var(0)
                w = restored.astype(np.float64).var(0)
                expected = np.sqrt(np.sum(v * v) / np.sum(v * w))
                self.assertAlmostEqual(book.scale, expected, delta=2.e-13)

    def test_every_byte_against_dense_keys(self):
        # Each of 40 byte positions sees all 256 values in a distinct order.
        j = np.arange(40)
        packed = (np.arange(256)[:, None] * (2*j + 1) + 29*j).astype(np.uint8)
        q = np.random.default_rng(299).standard_normal((35, 640)).astype(np.float32)
        q[0], q[1] = self.x.mean(0), 0.
        for bits, book in self.books.items():
            with self.subTest(bits=bits):
                indices = _unpack(packed, bits)
                z = book.levels[np.arange(320 // bits), indices]
                for scaled in (False, True):
                    dots = codec.scores(book, packed, q, scale=scaled)
                    self.assertEqual(dots.dtype, np.float32)
                    self.assertEqual(dots.shape, (35, 256))
                    expected = _dense(book, z, q, book.scale if scaled else 1.)
                    assert_array_max_ulp(dots, expected, maxulp=1)
                control = codec.projected(book, self.x[::31])
                exact = codec.exact(book, control, q)
                self.assertEqual(exact.dtype, np.float32)
                assert_array_max_ulp(exact, _dense(book, control, q), maxulp=1)


if __name__ == "__main__":
    unittest.main()

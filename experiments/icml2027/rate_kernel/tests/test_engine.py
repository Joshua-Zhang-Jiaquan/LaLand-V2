"""Generated, single-thread checks for the M byte accumulator."""

import ctypes as ct
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
from numpy.testing import assert_array_equal

from rate_archive import codec
from rate_kernel import engine
from rate_kernel.engine import Engine


def book(name="M"):
    rng = np.random.default_rng(703)
    blocks = []
    for bits, width in ((4, 160), (2, 320)):
        n = width if name == "M" else width//2
        levels = np.sort(rng.standard_normal((n, 1 << bits)).astype(np.float32))
        edges = .5 * (levels[:, 1:] + levels[:, :-1])
        blocks.append(codec.Block(bits, edges, levels))
    # Mix coordinates before the lookup without fitting to any observations.
    axes = np.kron(np.eye(320, dtype=np.float32), np.array([[.6, -.8], [.8, .6]], np.float32))
    columns = sum(len(b.edges) for b in blocks)
    axes = axes[:, rng.permutation(640)[:columns]]
    mean = rng.standard_normal(640).astype(np.float32)
    return codec.Book(name, mean, axes, tuple(blocks))


class EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine().__enter__()
        cls.addClassCleanup(cls.engine.close)
        cls.book = book()
        rng = np.random.default_rng(530)
        cls.q = rng.standard_normal((258, 640)).astype(np.float32)
        cls.codes = (np.arange(513)[:, None] + 7*np.arange(160)).astype(np.uint8)
        cls.q.setflags(write=False)
        cls.codes.setflags(write=False)

    def check(self, packet, q):
        want = codec.scores(self.book, packet, q)
        got = self.engine.scores(self.book, packet, q)
        self.assertEqual(got.shape, (len(q), len(packet)))
        self.assertEqual(got.dtype, np.float32)
        assert_array_equal(got.view(np.uint32), want.view(np.uint32))

    def test_all_codes_event_tiles_and_query_tails(self):
        for n, m in ((1, 1), (255, 31), (256, 32), (257, 33), (513, 258)):
            with self.subTest(events=n, queries=m):
                self.check(self.codes[:n], self.q[:m])

    def test_noncontiguous_readonly_strided_and_broadcast_inputs(self):
        self.check(self.codes[::-2, ::-1], self.q[::-7, ::-1])
        self.check(np.asfortranarray(self.codes[:15]), np.asfortranarray(self.q[:33]))
        self.check(np.broadcast_to(self.codes[1], (17, 160)), np.broadcast_to(self.q[6], (2, 640)))
        self.check(codec.encode(self.book, self.q[:18]), np.zeros((1, 640), np.float32))

    def test_every_fp64_partial_bit_including_cancellation_and_signed_zero(self):
        rng = np.random.default_rng(101)
        packet = self.codes[:257]
        for lanes in (1, 7, 32):
            actual = rng.standard_normal((len(packet), lanes))
            actual[:, 0] = 0.
            if lanes > 1:
                actual[:, 1] = -0.
            expected = actual.copy()
            for first in (0, 80):
                tables = rng.standard_normal((80, 256, lanes))
                tables[:, :, 0] = 0.
                tables[:4, :, 0] = np.array([1.e16, 1., -1.e16, 1.])[:, None]
                if lanes > 1:
                    tables[:, :, 1] = -0.
                for j, table in enumerate(tables):
                    expected += table[packet[:, first+j]]
                status = self.engine._lib.rate_add(
                    len(packet), lanes, first, packet, packet.nbytes,
                    tables, tables.nbytes, actual, actual.nbytes)
                self.assertEqual(status, 0)
                assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))

    def test_native_rejects_bad_dimensions_and_sizes_before_access(self):
        packet = self.codes[:1]
        tables = np.ones((80, 256, 1), np.float64)
        result = np.zeros((1, 1), np.float64)
        args = [1, 1, 0, packet, packet.nbytes, tables, tables.nbytes, result, result.nbytes]
        for i, wrong in ((0, 0), (0, ct.c_size_t(-1).value), (1, 0), (1, 33), (2, 1),
                         (4, 159), (6, tables.nbytes-1), (8, 9)):
            bad = args.copy()
            bad[i] = wrong
            self.assertNotEqual(self.engine._lib.rate_add(*bad), 0)
            self.assertEqual(result.item(), 0.)
        result.setflags(write=False)
        with self.assertRaises(ct.ArgumentError):
            self.engine._lib.rate_add(*args)

    def test_archive_and_query_rejection(self):
        packet, q = self.codes[:1], self.q[:1]
        for invalid in (None, (), packet[0], packet[:0], packet[:, :-1],
                        packet.astype(np.int8), np.ma.array(packet)):
            with self.assertRaises(ValueError):
                self.engine.scores(self.book, invalid, q)
        for invalid in (None, q[0], q[:0], q[:, :-1], q.astype(np.float64),
                        np.ma.array(q), np.full_like(q, np.inf), np.full_like(q, np.nan)):
            with self.assertRaises(ValueError):
                self.engine.scores(self.book, packet, invalid)
        for bad in (None, object(), book("H")):
            with self.assertRaises(ValueError):
                self.engine.scores(bad, packet, q)

    def test_temp_cleanup_context_lifetime_and_status_guard(self):
        self.assertFalse(Path(self.engine._lib._name).parent.exists())
        other = Engine()
        with self.assertRaises(RuntimeError):
            other.scores(self.book, self.codes[:1], self.q[:1])
        with patch.object(engine, "_library", return_value=Mock(rate_add=Mock(return_value=3))):
            with self.assertRaisesRegex(RuntimeError, "status 3"):
                with other as active:
                    with self.assertRaises(RuntimeError):
                        active.__enter__()
                    active.scores(self.book, self.codes[:1], self.q[:1])
        self.assertIsNone(other._lib)
        other.close()
        with self.assertRaises(RuntimeError):
            other.scores(self.book, self.codes[:1], self.q[:1])
        with self.assertRaises(RuntimeError):
            other.__enter__()

    def test_source_pins_and_compile_failure_cleanup(self):
        for field in ("CPP_SHA256", "CODEC_SHA256"):
            with patch.object(engine, field, ""), patch.object(engine, "run") as compiler:
                with self.assertRaises(RuntimeError):
                    Engine().__enter__()
                compiler.assert_not_called()
        with patch.object(engine, "run", side_effect=OSError("simulated")) as compiler:
            with self.assertRaises(OSError):
                Engine().__enter__()
            self.assertFalse(Path(compiler.call_args.kwargs["env"]["TMPDIR"]).exists())

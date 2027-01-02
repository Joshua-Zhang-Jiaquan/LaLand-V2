"""Synthetic boundary, chronology, storage and adapter checks for 40-byte keys."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

import archive_read
from dot_code import Archive, Reader, budget, close, codec, sample, LOCAL, PRIOR, TARGETS


def fake_book():
    return codec.Book(2, np.zeros(640, np.float32), np.eye(640, 160, dtype=np.float32),
                      np.tile(np.array([-1., 0., 1.], np.float32), (160, 1)),
                      np.tile(np.array([-2., -.5, .5, 2.], np.float32), (160, 1)), 1.2)


def address(h, words, ordinal, n, matrices):
    # Stand-in for the local score and confidence functions.
    assert h.shape == (LOCAL, 640) and len(ordinal) == len(h)
    return dict(dot=np.full((n + 2, len(h)), .75, np.float32),
                old=np.full(len(h), .3, np.float32),
                now=np.full((n, len(words)), .2, np.float32), indices=ordinal % 3)


def build(parent, h, profiles, matrices):
    assert profiles == ()
    return address(h, parent["r"]["words"], parent["ordinal"], TARGETS, matrices)


class CodeTest(unittest.TestCase):
    def test_edges_lower_ties_and_bit_order(self):
        book = fake_book()
        h = np.zeros((3, 640), np.float32)
        h[0, :4] = (-1, 0, 1, 2)
        h[1, :4] = (-2, -.5, .1, 1.01)
        h[2, :4] = (2, 1, 0, -1)
        packet = codec.encode(book, h)
        self.assertEqual(packet[:, 0].tolist(), [228, 228, 27])
        np.testing.assert_array_equal(packet[:, 1:], 85)
        self.assertTrue(np.array_equal(packet, np.vstack([codec.encode(book, x[None]) for x in h])))

    def test_repeated_cut_points(self):
        z = np.array([[0, -4], [0, -4], [0, -4], [0, -4], [1, -4], [1, -4],
                      [1, -4], [1, -4]], np.float32)
        e, levels, scale = codec._quantize(z, 4)
        np.testing.assert_array_equal(e, [[0, .5, 1], [-4] * 3])
        np.testing.assert_array_equal(levels, [[0, .5, 1, 1], [-4] * 4])
        self.assertEqual(scale, 1.)

    def test_prefix_sample(self):
        t = np.arange(16384, dtype=np.float32)
        t[16128:] = np.nan
        bits = (t.view(np.uint32) >> 16).astype(np.uint16)
        s = np.broadcast_to(bits[:, None], (16384, 640))
        rows = sample(s)
        self.assertEqual(rows.shape, (128, 640))
        idx = 63 + 126 * np.arange(128)
        np.testing.assert_array_equal(rows[:, 0].view(np.uint32) >> 16, bits[idx])
        bits[63] = 0x7F80
        with self.assertRaises(ValueError):
            sample(s)

    def test_input_validation(self):
        book = fake_book()
        word = np.zeros((1, 640), np.float32)
        values = codec.encode(book, word)
        for bad in (values[:, 1:], values.astype(np.uint16), values[:0]):
            with self.assertRaises(ValueError):
                codec.scores(book, bad, word)
        for bad in (word[:, 1:], word.astype(np.float64), word + np.nan, word[:0]):
            with self.assertRaises(ValueError):
                codec.encode(book, bad)
            with self.assertRaises(ValueError):
                codec.scores(book, values, bad)
        for change in (dict(scale=-1.), dict(bits=True), dict(axes=book.axes * 2),
                       dict(edges=book.edges[:, ::-1]), dict(levels=book.levels * np.nan)):
            with self.assertRaises(ValueError):
                replace(book, **change)
        for rows in (512, 777, 768):
            with self.assertRaises(ValueError):
                codec.fit(np.zeros((rows, 640), np.float32))

    def test_bytes_per_event(self):
        book = fake_book()
        shared = sum(v.nbytes for v in (book.mean, book.axes, book.edges, book.levels)) + 8
        for name in budget.ARMS:
            x = budget.count(name)
            if name in ("C2", "A", "T", "Z"):
                self.assertEqual(shared, x["shared"])
            self.assertEqual(x["archive"], PRIOR * (641 if name == "Z" else 41))
        self.assertEqual(budget.count("C2")["total"], 6228872)
        self.assertEqual(budget.count("C2")["gather_add"], 40 * 258 * PRIOR)
        self.assertEqual(budget.count("C2", 1, 1)["read_mac"], 160 * 256)
        self.assertEqual(budget.count("Z", 1, 1)["read_mac"], 160)
        self.assertIn("6,228,872", budget.render())

    def test_event_alignment_and_frozen_bytes(self):
        values = np.zeros((PRIOR, 40), np.uint8)
        conf = np.arange(PRIOR).astype(np.uint8)
        store = Archive("C2", fake_book(), values, conf)
        values[0, 1] = 1
        conf[:] = 3
        self.assertEqual(store.values[0, 1], 0)
        self.assertEqual(store.confidence[0], 0)
        with self.assertRaises(ValueError):
            store.values[0, 1] = 8
        with self.assertRaises(ValueError):
            replace(store, name="C1")
        with self.assertRaises(ValueError):
            replace(store, confidence=conf[1:])

    def test_close(self):
        # Compare independent code and surprise rotations on a full-width closed history.
        b = fake_book()
        earlier = np.broadcast_to(np.arange(PRIOR, dtype=np.float32)[:, None] - PRIOR // 2,
                                  (PRIOR, 640))
        past = np.linspace(0, 16, PRIOR, dtype=np.float32)
        normal = close({2: b}, "C2", earlier, past)
        rotated = close({2: b}, "T", earlier, past)
        np.testing.assert_array_equal(normal.old(), archive_read.quantized(past))
        np.testing.assert_array_equal(normal.old(), rotated.old())
        self.assertFalse(np.array_equal(normal.values, rotated.values))
        np.testing.assert_array_equal(normal.values, np.roll(rotated.values, PRIOR // 2, axis=0))
        with self.assertRaises(ValueError):
            close({2: b}, "A", earlier[1:], past[1:])
        with self.assertRaises(ValueError):
            close({2: b}, "C2", earlier, past + .1)

    def test_build_uses_only_local_trace_and_codes(self):
        book = fake_book()
        codes = np.zeros((PRIOR, 40), np.uint8)
        codes[:, 0] = np.arange(PRIOR) % 4
        store = Archive("C2", book, codes, np.full(PRIOR, 255, np.uint8))
        local = np.zeros((LOCAL, 640), np.float32)
        local[-258:, 0] = 1.
        o = np.arange(16384, dtype=np.int32)
        p = dict(ordinal=o, parent=np.zeros((256, 5)), r=dict(words=np.arange(5)))
        tm = SimpleNamespace(build=build, address=address)
        reader = Reader(tm, p, local, store, None)
        score = reader.build(())
        self.assertEqual(score["dot"].shape, (258, 16384))
        expected = book.levels[0, np.arange(PRIOR) % 4] / 640
        np.testing.assert_array_equal(score["dot"][0, :PRIOR], expected)
        np.testing.assert_array_equal(score["dot"][:, PRIOR:], .75)
        np.testing.assert_array_equal(score["old"][:PRIOR], 16)
        np.testing.assert_array_equal(score["indices"][:PRIOR], o[:PRIOR])
        np.testing.assert_array_equal(score["indices"][PRIOR:], o[PRIOR:] % 3)
        with self.assertRaises(ValueError):
            reader.address(local, p["r"]["words"], o.copy(), 256, None)

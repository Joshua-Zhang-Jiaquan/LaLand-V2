"""Generated closure, adapter and storage checks. No model tapes or outcomes."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import archive_read
import dot_code
import rate_archive as rate
from rate_archive import codec, budget, report


def book(name):
    parts = []
    for size, bits in budget.BLOCKS[name]:
        levels = np.arange(1 << bits, dtype=np.float32) - (1 << (bits - 1))
        values = np.repeat(levels[None, :], size, axis=0)
        parts.append(codec.Block(bits, values[:, :-1] + .5, values))
    width = sum(len(b.edges) for b in parts)
    return codec.Book(name, np.zeros(640, np.float32), np.eye(640, width, dtype=np.float32),
                      tuple(parts))


def address(keys, words, ordinal, n, matrices):
    assert keys.shape == (4096, 640) and ordinal.shape == (4096,)
    return dict(dot=np.full((n + 2, 4096), -.5, np.float32),
                old=np.arange(4096, dtype=np.float32) % 16,
                now=np.full((n, len(words)), .125, np.float32), indices=ordinal % 4)


def build(parent, keys, profiles, matrices):
    assert profiles == ()
    return address(keys, parent["r"]["words"], parent["ordinal"], 256, matrices)


class Earlier(TestCase):
    def test_storage(self):
        self.assertEqual(rate.ARMS, report.PATHS[5:])
        self.assertIs(rate.Reader.build, dot_code.Reader.build)
        self.assertIs(rate.Reader.evidence, dot_code.Reader.evidence)
        for name in rate.ARMS:
            b = book(rate.BASE[name])
            sizes = budget.count(name)
            params = [b.mean, b.axes] + [x for part in b.blocks for x in (part.levels, part.edges)]
            self.assertEqual(sizes["shared"], sum(x.nbytes for x in params))
            self.assertEqual(sizes["archive"], 12288 * (1 + sizes["key"]))
            self.assertEqual(sizes["key"], 1920 if name == "Z" else codec.BYTES[b.name])
            self.assertEqual(sizes["total"], sizes["archive"] + sizes["shared"] + 5308416)
        self.assertEqual(budget.count("M")["total"], 8546944)
        self.assertEqual(budget.count("M")["gather_add"], 258 * 12288 * 160)
        self.assertEqual(budget.count("H")["gather_add"], 258 * 12288 * 80)
        self.assertEqual(budget.count("Raw")["write_mac"], 0)
        self.assertEqual(budget.count("Raw")["query_mac"], 258 * 640)
        self.assertEqual(budget.count("Z")["gather_add"], 0)
        self.assertEqual(budget.render(), (Path(__file__).parents[1] / "BUDGET.md").read_text())
        for name, n in [("C2", 1), ("H", True), ("M", 0)]:
            with self.assertRaises(ValueError):
                budget.count(name, n)

    def test_exact_sample_and_masked_arrays(self):
        v = np.arange(16384, dtype=np.float32)[:, None]
        state = np.broadcast_to(v, (16384, 640))
        np.testing.assert_array_equal(rate.sample(state), dot_code.sample(state))
        with self.assertRaises(ValueError):
            rate.sample(np.ma.array(state))
        b = book("H")
        with self.assertRaises(ValueError):
            replace(b, mean=np.ma.masked_invalid(np.full(640, np.nan, dtype=np.float32)))
        with self.assertRaises(ValueError):
            codec.encode(b, np.ma.array(state[:3]))
        values = np.zeros((12288, 80), np.uint8)
        confidence = np.zeros(12288, np.uint8)
        with self.assertRaises(ValueError):
            rate.Archive("H", b, values, np.ma.masked_all_like(confidence))
        with self.assertRaises(ValueError):
            rate.Archive("H", b, np.ma.array(values), confidence)
        with self.assertRaises(ValueError):
            codec.scores(b, np.ma.array(values), state[:1])
        with self.assertRaises(ValueError):
            rate.close({"H": b}, "H", state[:12288], np.ma.zeros(12288, np.float32))
        with self.assertRaises(ValueError):
            report.summarize({}, {}, np.ma.zeros((64, 256), np.uint8))

    def test_closed(self):
        books = {"M": book("M")}
        x = np.broadcast_to((np.arange(12288, dtype=np.float32) % 7)[:, None] - 3.,
                            (12288, 640))
        s = np.linspace(0., 16., len(x), dtype=np.float32)
        a = rate.close(books, "M", x, s)
        t = rate.close(books, "T", x, s)
        z = rate.close(books, "Z", x, s)
        np.testing.assert_array_equal(t.values, np.roll(a.values, 6144, axis=0))
        self.assertFalse(np.array_equal(a.values, t.values))
        np.testing.assert_array_equal(z.values, x[:, :480])
        for code in (a, t, z):
            self.assertEqual(code.values.nbytes + code.confidence.nbytes,
                             budget.count(code.name)["archive"])
            np.testing.assert_array_equal(code.old(), archive_read.quantized(s))
            for v in (code.values, code.confidence):
                with self.assertRaises(ValueError):
                    v.flags.writeable = True
        q = np.zeros((3, 640), dtype=np.float32)
        q[0, 0], q[1, 161], q[2, 520] = 640., 640., 640.
        np.testing.assert_array_equal(z.dot(q), np.stack((x[:, 0], x[:, 0], np.zeros(len(x)))))
        np.testing.assert_array_equal(a.dot(q)[1], np.clip(x[:, 0], -2., 1.))
        np.testing.assert_array_equal(t.dot(q), np.roll(a.dot(q), 6144, axis=1))
        for changes in (dict(name="D2"), dict(name="Z"), dict(confidence=t.confidence[1:]),
                        dict(values=a.values[:, :-1]), dict(values=z.values)):
            with self.assertRaises(ValueError):
                replace(a, **changes)
        with self.assertRaises(ValueError):
            rate.close(books, "M", x[:-1], s)
        with self.assertRaises(ValueError):
            rate.close({"M": book("H")}, "M", x, s)
        s[-1] = np.nan
        with self.assertRaises(ValueError):
            rate.close(books, "Z", x, s)

    def test_local_boundary(self):
        parent = dict(ordinal=np.arange(16384), r=dict(words=[1, 2, 3]), parent=np.ones((256, 3)))
        h = np.zeros((4096, 640), np.float32)
        h[-258:, 0] = np.arange(258)
        old = rate.Archive("H", book("H"), np.zeros((12288, 80), np.uint8),
                           np.zeros(12288, np.uint8))
        api = SimpleNamespace(address=address, build=build)
        r = rate.Reader(api, parent, h, old, ())
        def score(self, q):
            assert self is old and np.shares_memory(q, h)
            np.testing.assert_array_equal(q, h[-258:])
            return np.full((258, 12288), .25, np.float32)
        with patch.object(rate.Archive, "dot", score):
            ans = r.build(())
        np.testing.assert_array_equal(ans["dot"][:, :12288], .25)
        np.testing.assert_array_equal(ans["dot"][:, 12288:], -.5)
        np.testing.assert_array_equal(ans["old"][:12288], 0.)
        np.testing.assert_array_equal(ans["old"][12288:], np.arange(4096) % 16)
        np.testing.assert_array_equal(ans["indices"][:12288], np.arange(12288))
        np.testing.assert_array_equal(ans["indices"][12288:], np.arange(4096) % 4)
        self.assertEqual(ans["now"].shape, (256, 3))
        with self.assertRaises(ValueError):
            rate.Reader(api, parent, h, None, ())
        with self.assertRaises(ValueError):
            r.address(h.copy(), parent["r"]["words"], parent["ordinal"], 256, ())

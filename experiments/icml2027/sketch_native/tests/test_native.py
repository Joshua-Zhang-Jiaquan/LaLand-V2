"""Generated inputs. This test module never constructs a neural model."""

from dataclasses import replace
import math
import unittest

import numpy as np

from dual_greedy import Emission, Projection
from sketch_clock import rows
from sketch_compose import compose
from sketch_index import Index, VOCAB
from sketch_law import predict
from sketch_lexical import Index as LexicalIndex
from sketch_native import Adapter
from sketch_trial.projection import Transform


def plain(x):
    return Emission(x, (), (), (), 0., -math.inf)


def source(x):
    # Invalid padding shares an ID with two valid sources. A third valid
    # position has exactly zero probability. Include FP32 simplex residuals.
    return Emission(x, (0, 0, 5, 0, 7), (False, True, True, True, True),
                    (0., *np.log(np.array([.2, .5, .3], np.float32)), -math.inf),
                    float(np.log(np.float32(.73))), float(np.log(np.float32(.27))))


def dense(e):
    """Independent probability-space construction with scatter-add."""
    x = e.logits.astype(np.float64)
    v = np.exp(x - x.max())
    v /= math.fsum(v)
    c = np.zeros_like(v)
    for word, valid, score in zip(e.ids, e.valid, e.pointer, strict=True):
        if valid:
            c[word] += math.exp(score)
    if c.any():
        c /= math.fsum(c)
    keep, copy = math.exp(e.log_keep), math.exp(e.log_copy)
    return (keep*v + copy*c) / (keep + copy)


class Native(unittest.TestCase):
    def check_dense(self, adapter, e):
        row = adapter.project(e)
        z = row.native
        p = Projection(e, len(e.logits), (), 0.)
        np.testing.assert_array_equal(row.logp, [-p.scores(j).base for j in range(len(e.logits))])
        d = dense(e)
        np.testing.assert_allclose(np.exp(row.logp), d, rtol=0., atol=2e-14)
        self.assertAlmostEqual(float(z.entropy[0]), -math.fsum(v*math.log(v) for v in d if v), 12)
        self.assertEqual(row.pred, p.greedy("base"))
        self.assertEqual(int(z.top[0, 0]), row.pred)
        np.testing.assert_array_equal(z.lp, row.logp[z.top])
        np.testing.assert_array_equal(z.scores, row.logp.astype(np.float32))
        self.assertIs(z.rank, adapter.identity)
        for a in (row.logp, *z):
            self.assertFalse(a.flags.writeable)
        return row

    def test_independent_mixture(self):
        rng = np.random.default_rng(811)
        for size in (16, 17, 96, 1051):
            adapter = Adapter(size)
            for dtype in (np.float32, np.float64):
                x = rng.normal(size=size).astype(dtype)
                before = x.copy()
                for e in (plain(x), source(x),
                          Emission(x, (0, 0), (False, False), (-math.inf, 0.), 0., -math.inf)):
                    row = self.check_dense(adapter, e)
                    expected = np.argsort(-dense(e), kind="stable")[:16]
                    np.testing.assert_array_equal(row.native.top[0], expected)
                np.testing.assert_array_equal(x, before)
                saved = row.logp.copy()
                x.fill(0)
                np.testing.assert_array_equal(row.logp, saved)

    def test_shift_tail_and_ties(self):
        adapter = Adapter(32)
        x = np.arange(32, dtype=np.float64)
        a = self.check_dense(adapter, source(x))
        b = self.check_dense(adapter, source(x-1.e9))
        np.testing.assert_array_equal(a.logp, b.logp)
        x[0], x[3] = -1.e50, -1.e4
        c = self.check_dense(adapter, source(x))
        self.assertLess(c.logp[3], -1.e4)
        self.assertGreater(c.logp[0], -3.)
        d = self.check_dense(adapter, plain(np.zeros(32)))
        np.testing.assert_array_equal(d.native.top[0], np.arange(16))
        # A tiny positive raw advantage is exactly tied after subtraction.
        x.fill(0.)
        x[-1] = 1.e-21
        d = self.check_dense(adapter, plain(x))
        np.testing.assert_array_equal(d.native.top[0], [31, *range(15)])

    def test_complete_pointer_bank(self):
        rng = np.random.default_rng(87)
        adapter = Adapter(96)
        for _ in range(12):
            ids = tuple(rng.integers(0, 24, 32).tolist())
            valid = rng.random(32) > .3
            weights = np.where(valid, rng.random(32), 0.)
            scores = np.full(32, -math.inf)
            scores[valid] = np.log(weights[valid]/weights.sum())
            e = Emission(rng.normal(size=96).astype(np.float32), ids, tuple(valid.tolist()),
                         tuple(scores), math.log(.28), math.log(.72))
            row = self.check_dense(adapter, e)
            np.testing.assert_array_equal(row.native.top[0],
                                          np.argsort(-dense(e), kind="stable")[:16])

    def test_full_text_width(self):
        adapter = Adapter()
        e = source(np.linspace(-7., 1., VOCAB, dtype=np.float32))
        row = adapter.project(e)
        self.assertEqual(adapter.identity.nbytes, 4*VOCAB)
        self.assertEqual(row.logp.nbytes, 8*VOCAB)
        self.assertEqual(row.native.scores.nbytes, 4*VOCAB)
        np.testing.assert_array_equal(row.native.rank, np.arange(VOCAB, dtype=np.int32))
        self.assertEqual(row.native.top.dtype, np.uint32)
        self.assertEqual(row.native.top.shape, (1, 16))
        p = Projection(e, VOCAB, (), 0.)
        for j in (0, 5, 7, 99, 1023, 1024, VOCAB-1):
            self.assertEqual(row.logp[j], -p.scores(j).base)

    def test_reject(self):
        for bad in (True, 15, 16., VOCAB+1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Adapter(bad)
        adapter = Adapter(16)
        x = np.zeros(16)
        e = source(x)
        for bad in (None, replace(e, logits=x[:-1]), replace(e, logits=x.astype(np.int64)),
                    replace(e, logits=x[::-1]), replace(e, logits=np.full(16, np.nan)),
                    replace(e, logits=np.r_[x[:-1], -1.e50]), replace(e, log_copy=0.),
                    replace(e, valid=()), replace(e, ids=(0, 0, 16, 0, 1)),
                    replace(e, valid=(False,)*5), replace(e, pointer=(0.,)*5),
                    replace(e, pointer=(0., math.nan, 0., 0., 0.))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                adapter.project(bad)


class Streaming(unittest.TestCase):
    def setUp(self):
        self.adapter = Adapter(96)
        self.t = Transform(np.zeros(64), np.ones(64), np.zeros(VOCAB))
        rng = np.random.default_rng(42)
        self.w = {k: rng.normal(scale=.2, size=40) for k in "LSFR"}
        self.h = np.zeros((1, 640), np.uint16)
        self.e = source(np.linspace(0., -2., 96))
        self.row = self.adapter.project(self.e)

    def read(self, idx, mode, row=None):
        return rows.forecast(idx, self.h, (row or self.row).native, self.t, self.w,
                             mode, lambda phase: None)

    def test_forecast_composition_and_accept(self):
        prompt = np.array([0, 6, 18, 20, 33, 5, 30, 0, 6], np.uint32)
        older = np.array([0, 6, 44, 19], np.uint32)
        with Index(32) as idx, LexicalIndex(32) as gl:
            gl.extend(older, np.zeros(len(older), np.uint64))
            gl.extend(prompt, np.zeros(len(prompt), np.uint64))
            idx.extend(prompt, np.full(len(prompt), 2**64-1, np.uint64))
            laws = {}
            for mode in "LSFR":
                key, _, _, (_, laws[mode]) = self.read(idx, mode)
            n = self.row.native
            data = rows._fetch(gl, gl.lexical(), 0, n.top[0, :15])
            data.agree.fill(0)
            b = rows._propose(data, n, self.t.frequency, gl.position, gl.nbytes, False).batch
            laws["GR"], _ = compose(predict(b, self.w["L"]), laws["L"], laws["R"])
            self.assertIn(44, laws["GR"]._batch.words)
            self.assertNotIn(44, laws["R"]._batch.words)
            self.assertEqual((idx.position, gl.position), (9, 13))
            for law in laws.values():
                # Independent dense greedy. The adjusted leader is clear of rounding ties.
                q = dense(self.e)
                ids = law._batch.words
                q[ids] *= np.exp(law.delta)
                q /= q.sum()
                self.assertEqual(law.pred[0], q.argmax())
                self.assertAlmostEqual(law.listed.sum()+law.residual[0], 1., 13)
                b = law._batch
                rest = 1. - math.fsum(math.exp(v) for v in b.logp)
                values = [math.exp(v+d) for v, d in zip(b.logp, law.delta, strict=True)]
                z = rest + math.fsum(values)
                self.assertAlmostEqual(law.residual[0], rest/z, 13)
                np.testing.assert_allclose(law.listed, np.array(values)/z, rtol=0., atol=1e-13)
                for token in (0, 18, 44, 95, n.top[0, 15]):
                    base, score = self.row.observe(law, token)
                    self.assertEqual(base, -self.row.logp[token])
                    self.assertAlmostEqual(score.nll[0], -math.log(q[token]), 6)
                    self.assertEqual(score.hit[0], token == q.argmax())
            idx.append(44, key)
            gl.append(44, 0)
            self.assertEqual((idx.position, gl.position), (10, 14))

    def test_padding_small_fixture_after_projection(self):
        n = self.row.native
        full = n._replace(rank=Adapter().identity, scores=np.pad(
            n.scores, (0, VOCAB-96), constant_values=np.finfo(np.float32).min))
        with Index(16) as idx:
            idx.append(30, np.uint64(2**64-1))
            _, _, _, (_, law) = self.read(idx, "R")
            _, _, _, (_, padded) = rows.forecast(idx, self.h, full, self.t, self.w,
                                                  "R", lambda phase: None)
        np.testing.assert_array_equal(law.listed, padded.listed)
        self.assertIn(30, padded._batch.words)
        self.assertEqual(self.row.observe(padded, 30)[0], -self.row.logp[30])

    def test_reserved_wins_without_postings(self):
        self.w["L"].fill(0.)
        self.w["L"][0] = -6.
        row = self.adapter.project(plain(np.zeros(96)))
        with Index(16) as idx:
            _, _, _, (_, law) = self.read(idx, "L", row)
        self.assertEqual(law.pred[0], 15)
        self.assertNotIn(15, law._batch.words)
        _, win = row.observe(law, 15)
        _, tied = row.observe(law, 95)
        self.assertTrue(win.hit[0])
        self.assertFalse(tied.hit[0])
        self.assertEqual(win.nll[0], tied.nll[0])

    def test_require_matching_law(self):
        with Index(16) as idx:
            _, _, _, (_, law) = self.read(idx, "S")
        with self.assertRaisesRegex(ValueError, "completed"):
            self.row.observe(None, object())
        other = self.adapter.project(plain(np.ones(96)))
        with self.assertRaisesRegex(ValueError, "ranking"):
            other.observe(law, 0)
        for y in (-1, 96, True, 1.5):
            with self.assertRaises(ValueError):
                self.row.observe(law, y)


if __name__ == "__main__":
    unittest.main()

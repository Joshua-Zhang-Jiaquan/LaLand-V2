"""Generated checks only. No checkpoint, data split or queue access."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import competition
import sketch_law as law
import prefix_ridge as ridge
from prefix_ridge import reference, scoring


class LinearMemory(unittest.TestCase):
    def test_direct_oracle_every_prefix(self):
        rng = np.random.default_rng(42)
        for d in (1, 3, 8, 64):
            w = rng.integers(5, size=33, dtype=np.int32)
            k = ridge.normalize(np.clip(rng.normal(size=(len(w), d)), -4., 4.))
            k[3:9] = k[2]
            k[[0, 10, 32]] = 0.
            ids = np.array([2, 1, 4, 3, 248069], np.int32)
            state = ridge.Memory(d, 5)
            for i, (word, q) in enumerate(zip(w, k, strict=True)):
                ref = reference.solve(k[:i], w[:i], q, ids)
                actual = state.read(q, ids, ridge.MODES)
                recovered = ridge.Memory.prefill(k[:i], w[:i], 0).read(q, ids, ridge.MODES)
                for mode in ridge.MODES:
                    for j in range(2):
                        assert_allclose(actual[mode][j], ref[mode][j], atol=2e-12, rtol=0.)
                        assert_allclose(recovered[mode][j], ref[mode][j], atol=2e-12, rtol=0.)
                self.assertEqual(state.n, i)
                state.append(q, word)
            self.assertEqual(state.nbytes, ridge.storage(d, 5))

    def test_unchanged_prefix_and_real_crop(self):
        rng = np.random.default_rng(42)
        raw = rng.uniform(-4., 4., (60, 10))
        keys = ridge.normalize(raw)
        assert_array_equal(keys, np.vstack([ridge.normalize(r[None]) for r in raw]))
        words = rng.integers(9, size=60, dtype=np.int32)
        ids = np.tile(np.arange(9, dtype=np.int32), 16)
        ptr = np.arange(17, dtype=np.int32) * 9
        for w in (60, 20):
            a, _ = ridge.trace(keys, words, ptr, ids, width=w)
            for j in range(16):
                key2, words2 = keys.copy(), words.copy()
                i = 44 + j
                words2[i:] = (words2[i:]+1) % 9
                key2[i+1:] *= -1.
                b, _ = ridge.trace(key2, words2, ptr, ids, width=w)
                ref = reference.solve(keys[60-w:i], words[60-w:i], keys[i], ids[:9])
                for m in a:
                    assert_array_equal(a[m][:ptr[j+1]], b[m][:ptr[j+1]])
                    assert_allclose(a[m][ptr[j]:ptr[j+1]], ref[m][1], atol=2e-12, rtol=0.)
        p, _ = ridge.trace(keys, words, ptr, ids, width=16, modes=("two",))
        assert_array_equal(p["two"][:9], 0.)

    def test_singular_and_empty(self):
        d = 4
        m = ridge.Memory(d, 1)
        q = np.eye(d)[2]
        for _ in range(13):
            m.append(q, 9)
        r = m.read(q, np.array([], np.int32), ridge.MODES)
        for v, f in r.values():
            assert_allclose(v, q/4.25, rtol=0., atol=1e-14)
            self.assertEqual(f.shape, (0, 3))
        for v, x in m.read(np.zeros(d), np.array([9], np.int32), ridge.MODES).values():
            assert_array_equal(v, 0.)
            assert_array_equal(x, 0.)
        with self.assertRaises(ValueError):
            m.append(q, 6)
        self.assertEqual(m.n, 13)

    def test_invalid_input(self):
        m = ridge.Memory(2, 2)
        q = np.array([1., 0.])
        for word in (-1, 248070, True, 0.25):
            with self.assertRaises(ValueError):
                m.append(q, word)
        for a in (2*q, q.astype(np.float32), np.full(2, np.nan), np.full(2, 1.e-300)):
            with self.assertRaises(ValueError):
                m.append(a, 0)
        for ids in ([3, 3], [-1], [248070]):
            with self.assertRaises(ValueError):
                m.read(q, np.asarray(ids, np.int32))
        with self.assertRaises(ValueError):
            m.read(q, np.array([], np.int32), modes=("one", "one"))
        with self.assertRaises(ValueError):
            ridge.normalize(np.full((6, 4), 4.0001))
        self.assertEqual(m.n, 0)

    def test_column_rotation(self):
        rng = np.random.default_rng(124)
        k = ridge.normalize(rng.uniform(-1., 1., (100, 24)))
        r, _ = np.linalg.qr(rng.normal(size=(24, 24)))
        w = rng.integers(20, size=99, dtype=np.int32)
        ids = np.arange(23, dtype=np.int32)
        a = ridge.Memory.prefill(k[:-1], w).read(k[-1], ids, ridge.MODES)
        b = ridge.Memory.prefill(k[:-1] @ r, w).read(k[-1] @ r, ids, ridge.MODES)
        for m in ridge.MODES:
            assert_allclose(a[m][0] @ r, b[m][0], atol=1.e-13, rtol=0.)
            assert_allclose(a[m][1], b[m][1], atol=1.e-13, rtol=0.)


class Scoring(unittest.TestCase):
    def setUp(self):
        self.rng = r = np.random.default_rng(75)
        self.ids = np.array([2, 0, 2, 3, 1, 1, 2], np.int32)
        self.p = np.array([[.35, .19, .41, .05], [.1, .08, .5, .32], [.21, .43, .25, .11]])
        self.ptr = np.array([0, 2, 5, 7], np.int32)
        self.row = np.repeat(np.arange(3), np.diff(self.ptr))
        self.logp = np.log(self.p)
        x = r.random((len(self.ids), 40), dtype=np.float32)
        x[:, 0] = 1.
        batch = law.Batch(self.ptr, self.ids, self.logp[self.row, self.ids], x,
                          top=np.array([2, 2, 1], np.int32), high=self.logp.max(1),
                          residual_top=np.array([1, 0, 0], np.int32),
                          residual_high=self.logp[np.arange(3), [1, 0, 0]])
        self.base = competition.predict(batch, r.normal(0, .2, 40), r.normal(0, .1, 1168), "once")
        self.x = scoring.features(self.base, r.normal(size=(len(self.ids), 3)))
        self.d = scoring.features(self.base, None)
        self.y = np.array([1, 3, 1], np.int32)
        self.target = self.logp[np.arange(3), self.y]
        self.w = r.normal(0, .5, scoring.DIM)
        self.rowset = scoring.Examples.observed(self.base, self.x, self.y, self.target)

    def test_native_tail_enumeration(self):
        for x in (self.x, self.d):
            f = scoring.predict(self.base, x, self.w)
            actual = f.observe(self.y, self.target)
            lifted = self.p.copy()
            lifted[self.row, self.ids] *= np.exp(self.base.delta + 4.*np.tanh(x @ self.w / 4.))
            lifted /= lifted.sum(1, keepdims=True)
            assert_allclose(f.listed, lifted[self.row, self.ids], rtol=0., atol=1e-14)
            assert_array_equal(f.pred, lifted.argmax(1))
            assert_allclose(actual.nll, -np.log(lifted[np.arange(3), self.y]), atol=1e-14, rtol=0.)
            self.assertLessEqual(np.abs(f.delta - self.base.delta).max(), 4.)

    def test_gradient_and_join(self):
        v, g = self.rowset.objective(self.w)
        extended = scoring.Examples.join([self.rowset]*3)
        v2, g2 = extended.objective(self.w)
        self.assertAlmostEqual(v, v2, places=13)
        assert_allclose(g, g2, atol=1.e-14, rtol=0.)
        actual = scoring.predict(self.base, self.x, self.w).observe(self.y, self.target)
        self.assertAlmostEqual(v, actual.nll.mean()+.5*scoring.L2*(self.w@self.w), places=13)
        def value(w):
            return extended.objective(w)[0]
        eps = 1.e-5
        numeric = [(value(self.w + d) - value(self.w - d)) / (2*eps)
                   for d in eps * np.eye(len(g))]
        assert_allclose(g, numeric, atol=2.e-9, rtol=0.)

    def test_identity_and_fit(self):
        same = scoring.predict(self.base, self.x, np.zeros(scoring.DIM))
        assert_array_equal(same.pred, self.base.pred)
        assert_allclose(same.listed, self.base.listed, atol=1e-15, rtol=0.)
        fitted = self.rowset.fit()
        self.assertLess(fitted.fun, self.rowset.objective(np.zeros(scoring.DIM))[0])
        self.assertTrue(fitted.success)

    def test_empty_rows(self):
        s = np.zeros(3, np.int32)
        e = np.empty(0, np.int32)
        b = law.Batch(s, e, np.zeros(0), np.zeros((0, 40), np.float32))
        f = law.predict(b, np.zeros(40))
        x = scoring.features(f, None)
        rows = scoring.Examples.observed(f, x, np.array([2, 1], np.int32), np.log([.3, .7]))
        assert_array_equal(scoring.predict(f, x, self.w).residual, np.ones(2))
        v, g = rows.objective(np.zeros_like(self.w))
        assert_array_equal(g, 0.)
        self.assertAlmostEqual(v, -np.log([.3, .7]).mean())

    def test_rank_without_gram(self):
        a = np.eye(scoring.DIM, dtype=np.float32)
        a[2, 2], a[3, 3] = 2.e-7, 5.e-8
        self.assertEqual(scoring.design_rank(a), scoring.DIM-1)
        self.assertEqual(scoring.design_rank(np.zeros_like(a)), 0)
        self.assertEqual(scoring.design_rank(a[:0]), 0)
        self.assertEqual(scoring.design_rank(np.tile(a, (200, 1))), scoring.DIM-1)

    def test_malformed(self):
        for w in (self.w[:-1], self.w.astype(np.float32), np.full_like(self.w, np.inf)):
            with self.assertRaises(ValueError):
                scoring.predict(self.base, self.x, w)
        y = self.rowset.target.copy()
        y[2] = 0
        with self.assertRaises(ValueError):
            scoring.Examples(self.x, self.base.listed, self.base.residual, self.ptr, y, self.rowset.loss)
        with self.assertRaises(ValueError):
            scoring.features(self.base, self.x)

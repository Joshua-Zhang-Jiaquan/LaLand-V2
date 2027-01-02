"""Generated panels. The independent reference expands every word in the vocabulary."""

import unittest
from unittest.mock import patch

import numpy as np

import competition as c
import sketch_law as law


MODES = ("once", "fixed", "update")


def ids(x):
    return np.array(x, np.int32)


def panel():
    rng = np.random.default_rng(913)
    native = rng.dirichlet(np.ones(7), size=5)
    lp = np.log(native)
    top = ids(native.argmax(axis=1))
    rows, words, other, ptr = [], [], [], [0]
    for i, width in enumerate((1, 5, 3, 6, 2)):
        choices = rng.permutation(native.shape[1])
        subset = [top[i], *choices[choices != top[i]][: width - 1]]
        rows.extend([i] * width)
        words.extend(subset)
        ptr.append(len(words))
        remaining = native[i].copy()
        remaining[subset] = 0.0
        other.append(remaining.argmax())
    features = rng.normal(size=(len(words), 40)).astype(np.float32)
    i = np.arange(5)
    b = law.Batch(
        ids(ptr),
        ids(words),
        lp[rows, words],
        features,
        top=top,
        high=lp[i, top],
        residual_top=ids(other),
        residual_high=lp[i, other],
    )
    y = ids([top[0], other[1], words[8], other[3], top[4]])
    theta = rng.normal(0.0, 0.19, 40)
    params = rng.normal(0.0, 0.22, 1168)
    return b, native, theta, params, y, lp[i, y]


def dense(b, native, theta, candidates, mode):
    """Recompute with full softmaxes and a batch of perturbations, no ragged reductions."""
    n, vocab = native.shape
    batch = len(candidates)
    X = np.zeros((n, vocab, 40))
    mask = np.zeros_like(native, dtype=bool)
    for j, (lo, hi) in enumerate(zip(b.ptr, b.ptr[1:])):
        X[j, b.words[lo:hi]] = b.X[lo:hi]
        mask[j, b.words[lo:hi]] = True
    A, W, V, v = np.split(candidates, [640, 896, 1152], axis=1)
    A, W, V = A.reshape(batch, 40, 16), W.reshape(batch, 16, 16), V.reshape(batch, 16, 16)
    h = np.tanh(X.reshape(-1, 40) @ A).reshape(batch, n, vocab, 16)
    raw = X @ theta

    def probabilities(a):
        mass = native * np.exp(np.where(mask, 12.0 * np.tanh(a / 12.0), 0.0))
        return mass / mass.sum(axis=-1, keepdims=True)

    first = probabilities(raw)
    q, u = first, h
    for _ in range(1 if mode == "once" else 2):
        read = first if mode == "fixed" else q
        pool = np.sum(read[..., None] * h, axis=2)
        memory = (pool @ V)[:, :, None, :]
        state = (u.reshape(batch, -1, 16) @ W).reshape(h.shape)
        u = np.tanh(h + memory + state)
        q = probabilities(raw + np.einsum("bjki,bi->bjk", u, v))
    return q


def finite_differences(b, native, theta, params, mode, y):
    # Every parameter, in small batches. Neither the scorer nor the analytic
    # objective participates in the numerical estimate.
    eps = 5.0e-6
    result = np.empty_like(params)
    for start in range(0, len(params), 32):
        cols = np.arange(start, min(start + 32, len(params)))
        j = np.arange(len(cols))
        test = np.tile(params, (2 * len(j), 1))
        test[j, cols] += eps
        test[j + len(j), cols] -= eps
        q = dense(b, native, theta, test, mode)
        values = -np.log(q[:, np.arange(len(y)), y]).mean(axis=1)
        result[cols] = (values[j] - values[j + len(j)]) / (2 * eps)
    return result


class CompetitionTest(unittest.TestCase):
    def test_dense_forecast_and_all_finite_differences(self):
        b, native, t, p, y, target = panel()
        for x in (b.X, b.words, b.ptr, b.logp, t, p, y, target):
            x.flags.writeable = False
        scores = {}
        for mode in MODES:
            with self.subTest(mode=mode):
                f = c.predict(b, t, p, mode)
                self.assertIsInstance(f, law.Forecast)
                scores[mode] = f.listed
                q = dense(b, native, t, p[None], mode)[0]
                np.testing.assert_allclose(f.listed, q[b._row, b.words], rtol=2e-13, atol=2e-15)
                np.testing.assert_array_equal(f.pred, q.argmax(axis=1))
                np.testing.assert_allclose(
                    f.observe(y, target).nll, -np.log(q[np.arange(b.n), y]), rtol=0, atol=3e-14
                )
                q[b._row, b.words] = 0.0
                np.testing.assert_allclose(f.residual, q.sum(axis=1), rtol=0, atol=1e-14)
                np.testing.assert_allclose(b._sum(f.listed) + f.residual, 1.0, rtol=0, atol=1e-14)
                value, grad = c.objective(b, t, p, mode, y, target)
                self.assertEqual(value, f.observe(y, target).nll.mean())
                self.assertEqual(grad.shape, (1168,))
                self.assertEqual(grad.dtype, np.float64)
                for part in np.split(grad, [640, 896, 1152]):
                    self.assertGreater(np.linalg.norm(part), 1e-5)
                reference = finite_differences(b, native, t, p, mode, y)
                np.testing.assert_allclose(grad, reference, rtol=0.0, atol=9.0e-10)
        self.assertGreater(np.max(abs(scores["fixed"] - scores["update"])), 1e-4)
        self.assertGreater(np.max(abs(scores["once"] - scores["fixed"])), 1e-4)

    def test_zero_readout_replays_frozen_score_and_gradients(self):
        b, _, t, p, y, target = panel()
        p[-16:] = 0.0
        original = law.predict(b, t)
        for mode in MODES:
            f = c.predict(b, t, p, mode)
            for key in ("listed", "residual", "delta", "adjustment", "scale", "pred", "logz"):
                a, before = getattr(f, key), getattr(original, key)
                self.assertEqual(a.tobytes(), before.tobytes())
                self.assertFalse(a.flags.writeable)
            value, grad = c.objective(b, t, p, mode, y, target)
            self.assertEqual(value, original.observe(y, target).nll.mean())
            np.testing.assert_array_equal(grad[:-16], 0.0)
            self.assertGreater(np.linalg.norm(grad[-16:]), 0.0)

    def test_pool_work_and_weight_source(self):
        b, _, t, p, _, _ = panel()
        reduce_rows = c._Rows.sum
        for mode in MODES:
            pooled = []

            def record(group, values):
                if values.ndim == 2:
                    pooled.append(values.copy())
                return reduce_rows(group, values)

            with patch.object(c._Rows, "sum", record):
                c.predict(b, t, p, mode)
            self.assertEqual(len(pooled), 1 if mode == "once" else 2)
            if mode != "once":
                self.assertEqual(np.array_equal(*pooled), mode == "fixed")

    def test_row_isolation_and_whole_row_windows(self):
        b, _, t, p, y, target = panel()
        X = b.X.copy()
        X[b.ptr[2] : b.ptr[3]] *= -3.0
        changed = law.Batch(
            b.ptr,
            b.words,
            b.logp,
            X,
            top=b._top,
            high=b._high,
            residual_top=b._other,
            residual_high=b._other_lp,
        )

        def single_rows(batch):
            for i in range(batch.n):
                yield slice(i, i + 1), slice(int(batch.ptr[i]), int(batch.ptr[i + 1]))

        for mode in MODES:
            f = c.predict(b, t, p, mode)
            g = c.predict(changed, t, p, mode)
            self.assertFalse(np.array_equal(f.listed, g.listed))
            for key in ("delta", "listed"):
                use = b._row != 2
                np.testing.assert_array_equal(getattr(f, key)[use], getattr(g, key)[use])
            for key in ("logz", "pred", "residual"):
                use = np.arange(b.n) != 2
                np.testing.assert_array_equal(getattr(f, key)[use], getattr(g, key)[use])
            val, grad = c.objective(b, t, p, mode, y, target)
            with patch.object(c, "_windows", single_rows):
                other = c.predict(b, t, p, mode)
                val2, grad2 = c.objective(b, t, p, mode, y, target)
            np.testing.assert_allclose(other.listed, f.listed, rtol=0, atol=3.0e-14)
            self.assertAlmostEqual(val, val2, delta=1.0e-14)
            np.testing.assert_allclose(grad, grad2, rtol=0, atol=3.0e-14)

    def test_real_window_and_frozen_s_boundaries(self):
        # Cross both the S matvec block boundary and the hidden-state window.
        # A list longer than any deployment list must still be processed whole.
        rng = np.random.default_rng(907)
        widths = np.full(4097, 4, np.int32)
        widths[2] = 130
        widths[3] = widths[-1] = 0
        ptr = ids(np.r_[0, np.cumsum(widths)])
        size = int(ptr[-1])
        x = rng.standard_normal((size, 40), dtype=np.float32)
        words = np.arange(size, dtype=np.int32) - np.repeat(ptr[:-1], widths)
        b = law.Batch(ptr, words, np.full(size, -6.0), x)
        t = rng.normal(size=40) * 0.2
        p = rng.normal(size=1168) * 0.19
        p[-16:] = 0.0
        f = c.predict(b, t, p, "update")
        original = law.predict(b, t)
        for name in ("listed", "delta", "logz", "residual"):
            np.testing.assert_array_equal(getattr(f, name), getattr(original, name))
        p[-16:] = 0.2
        y, target = np.zeros(b.n, np.int32), np.full(b.n, -6.0)
        value, gradient = c.objective(b, t, p, "update", y, target)
        direction = rng.normal(size=1168)
        direction /= np.linalg.norm(direction)

        def loss(epsilon):
            return c.predict(b, t, p + epsilon * direction, "update").observe(y, target).nll.mean()

        self.assertEqual(value, loss(0.0))
        self.assertAlmostEqual(
            gradient @ direction, (loss(1e-5) - loss(-1e-5)) / 2e-5, delta=1.0e-9
        )

    def test_empty_and_repeated_ids_extreme_targets(self):
        _, _, t, p, _, _ = panel()
        b = law.Batch(
            ids([0, 0, 2, 2, 3, 3]),
            ids([7, 3, 7]),
            np.array([-1000.0, -3.0, -2.0]),
            np.ones((3, 40), np.float32),
        )
        y, target = ids([7] * 5), np.array([-1.0, -1000.0, -1.0, -2.0, -1.0])
        empty = law.Batch(ids([0, 0, 0]), ids([]), np.empty(0), np.empty((0, 40), np.float32))
        for mode in MODES:
            f = c.predict(b, t, p, mode)
            self.assertIsNone(f.pred)
            np.testing.assert_array_equal(f.residual[[0, 2, 4]], 1.0)
            score = f.observe(y, target)
            self.assertIsNone(score.hit)
            val, grad = c.objective(b, t, p, mode, y, target)
            self.assertEqual(val, score.nll.mean())
            self.assertTrue(np.isfinite(grad).all())
            np.testing.assert_array_equal(c.predict(empty, t, p, mode).residual, 1.0)
            val, grad = c.objective(empty, t, p, mode, ids([1, 1]), np.array([-1.0, -3.0]))
            self.assertEqual(val, 2.0)
            np.testing.assert_array_equal(grad, 0.0)

    def test_rank_residual_and_global_ties(self):
        X = np.zeros((5, 40), np.float32)
        X[0, 0] = -1.0
        b = law.Batch(
            ids([0, 1, 3, 5]),
            ids([2, 7, 6, 4, 3]),
            np.log([0.6, 0.25, 0.25, 0.3, 0.3]),
            X,
            top=ids([2, 6, 3]),
            high=np.log([0.6, 0.25, 0.3]),
            residual_top=ids([1, 5, 8]),
            residual_high=np.log([0.3, 0.25, 0.3]),
        )
        _, _, t, p, _, _ = panel()
        t[0] = 1000.0
        for mode in MODES:
            f = c.predict(b, t, p, mode)
            np.testing.assert_array_equal(f.pred, [1, 5, 3])
            self.assertEqual(f.delta[0], -12.0)
            self.assertTrue(f.observe(f.pred, np.log([0.3, 0.25, 0.3])).hit.all())

    def test_mass_adjustment_and_unclipped_training_loss(self):
        exact = np.log([0.55, 0.45])
        supplied = exact.copy()
        supplied[1] = np.float32(exact[1])
        b = law.Batch(ids([0, 2]), ids([1, 2]), supplied, np.ones((2, 40), np.float32))
        _, _, t, p, _, _ = panel()
        f = c.predict(b, t, p, "update")
        self.assertGreater(f.adjustment[0], 0.0)
        np.testing.assert_array_equal(f.scale, b._scale)
        self.assertEqual(f.residual[0], 0.0)
        self.assertEqual(
            f.observe(ids([2]), exact[1:]).nll.mean(),
            c.objective(b, t, p, "update", ids([2]), exact[1:])[0],
        )
        # A listed lp stored in FP32 can differ from the exact target by a few ulps.
        X = np.zeros((2, 40), np.float32)
        X[:, 0] = [1.0, -1.0]
        lp = np.log([0.5])
        b = law.Batch(ids([0, 2]), ids([1, 2]), np.full(2, float(np.float32(lp[0]))), X)
        t[0] = 32.0
        p.fill(0.0)
        p[:16] = 0.5
        f = c.predict(b, t, p, "update")
        self.assertTrue(f.observe(ids([1]), lp).clipped[0])
        val, grad = c.objective(b, t, p, "update", ids([1]), lp)
        self.assertLess(val, 0.0)
        self.assertEqual(val, f.logz[0] - lp[0] - f.delta[0])
        self.assertGreater(np.linalg.norm(grad), 0.0)

    def test_contract_and_target_validation(self):
        b, _, t, p, y, target = panel()
        for bad in (
            p[:-1],
            p.astype(np.float32),
            p.reshape(73, 16),
            p[::-1],
            np.ma.array(p),
            np.full(1168, np.nan),
        ):
            with self.assertRaises(ValueError):
                c.predict(b, t, bad, "once")
        for bad in (t[:39], np.ones(40, np.float32), np.full(40, np.inf)):
            with self.assertRaises(ValueError):
                c.predict(b, bad, p, "fixed")
        bad = law.Batch(b.ptr, b.words, b.logp, b.X[:, :39])
        with self.assertRaises(ValueError):
            c.predict(bad, t, p, "fixed")
        with self.assertRaises(ValueError):
            c.predict(b, t, p, "twice")
        with self.assertRaises(ValueError):
            c.objective(b, t, p, "update", y, target - 1.0)
        with self.assertRaises(TypeError):
            c.predict(b, t, p, "once", labels=y)


if __name__ == "__main__":
    unittest.main()

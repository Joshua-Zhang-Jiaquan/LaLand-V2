"""Generated ragged panels checked against complete finite vocabularies."""

import unittest

import numpy as np

from sketch_law import Batch, fit, objective, predict


def ids(x):
    return np.array(x, np.int32)


def features(x):
    return np.array(x, np.float32)


def panel():
    rng = np.random.default_rng(907)
    n, v = 81, 24
    p = rng.dirichlet(np.ones(v), size=n)
    rows = np.arange(n)
    labels = ids(rng.integers(v, size=n))
    top = ids(p.argmax(axis=1))
    labels[::3] = top[::3]
    words, ptr, other = [], [0], []
    for i in rows:
        chosen = rng.permutation(v)
        chosen = chosen[chosen != top[i]][:i % 16]
        words.extend([*chosen, top[i]])
        mask = p[i].copy()
        mask[words[ptr[-1]:]] = 0
        other.append(mask.argmax())
        ptr.append(len(words))
    X = features(rng.normal(size=(len(words), 7)))
    X[:, 0] = 1
    scores = np.log(p)
    b = Batch(ids(ptr), ids(words), scores[np.repeat(rows, np.diff(ptr)), words], X,
              top=top, high=scores[rows, top], residual_top=ids(other), residual_high=scores[rows, other])
    return b, p, labels, scores[rows, labels], rng.normal(size=X.shape[1])


class Law(unittest.TestCase):
    def test_dense_normalization_loss_greedy_and_gradient(self):
        b, p, y, target, theta = panel()
        f = predict(b, theta)
        got = f.observe(y, target)
        truth = np.zeros_like(p)
        X = np.zeros((*p.shape, len(theta)))
        i = np.arange(len(p))
        truth[i, y] = 1.
        row = np.repeat(i, np.diff(b.ptr))
        X[row, b.words] = b.X
        tanh = np.tanh(X @ theta / 12)
        weights = p * np.exp(12 * tanh)
        z = weights.sum(axis=1)
        q = weights / z[:, None]
        np.testing.assert_allclose(f.listed, q[row, b.words], rtol=1e-13)
        np.testing.assert_allclose(f.logz, np.log(z), atol=2e-14)
        np.testing.assert_allclose(got.nll, -np.log(q[i, y]), atol=2e-14)
        np.testing.assert_array_equal(got.pred, q.argmax(axis=1))
        np.testing.assert_array_equal(got.hit, q.argmax(axis=1) == y)
        self.assertFalse(got.clipped.any())
        l2 = .17
        loss, grad = objective(theta, b, y, target, l2)
        expected = np.einsum("ijk,ij->k", X, (q - truth) * (1 - tanh**2)) / len(p)
        self.assertAlmostEqual(loss, got.nll.mean() + l2 * np.sum(theta**2) / 2, places=13)
        np.testing.assert_allclose(grad, expected + l2 * theta, atol=1e-14)
        q[row, b.words] = 0.
        np.testing.assert_allclose(f.residual, q.sum(axis=1), atol=3e-15)
        self.assertEqual(got.pred.dtype, np.int32)

    def test_finite_differences_and_fit(self):
        b, _, y, target, theta = panel()
        def loss(t):
            return objective(t, b, y, target, .2)[0]
        eps = 1e-5
        fd = [(loss(theta + d) - loss(theta - d)) / (2 * eps) for d in eps*np.eye(len(theta))]
        np.testing.assert_allclose(objective(theta, b, y, target, .2)[1], fd, atol=1e-9, rtol=0)
        result = fit(b, y, target, .2, maxiter=100, ftol=1e-14, gtol=1e-9)
        self.assertTrue(result.success, result.message)
        self.assertEqual(result.x.shape, theta.shape)
        self.assertLess(result.fun, loss(np.zeros_like(theta)))
        self.assertLess(np.abs(result.jac).max(), 1e-6)
        self.assertFalse(fit(b, y, target, .2, maxiter=1).success)

    def test_targets_and_later_features_do_not_change_forecast(self):
        b, _, y, target, theta = panel()
        f = predict(b, theta)
        score = f.observe(y, target)
        again = f.observe(b._top, b._high)
        self.assertFalse(np.array_equal(score.nll, again.nll))
        np.testing.assert_array_equal(score.pred, again.pred)
        cutoff = 24
        X = b.X.copy()
        X[b.ptr[cutoff]:] *= -5
        changed = Batch(b.ptr, b.words, b.logp, X, top=b._top, high=b._high,
                        residual_top=b._other, residual_high=b._other_lp)
        later = predict(changed, theta)
        np.testing.assert_array_equal(f.listed[:b.ptr[cutoff]], later.listed[:b.ptr[cutoff]])
        np.testing.assert_array_equal(f.logz[:cutoff], later.logz[:cutoff])
        np.testing.assert_array_equal(f.pred[:cutoff], later.pred[:cutoff])
        self.assertFalse(np.array_equal(f.logz[cutoff:], later.logz[cutoff:]))
        with self.assertRaises(ValueError):
            f.listed[0] = .5

    def test_empty_positions_and_extreme_logits(self):
        b = Batch(ids([0, 0, 1, 1, 2, 2]), ids([5, 5]), np.array([-1000., -2.]),
                  features([[1], [-1]]))
        f = predict(b, np.array([1e12]))
        np.testing.assert_equal(f.delta, [12., -12.])
        np.testing.assert_equal(f.residual[[0, 2, 4]], 1.)
        score = f.observe(ids([5]*5), np.array([-1., -1000., -1., -2., -1.]))
        self.assertIsNone(score.pred)
        self.assertIsNone(score.hit)
        np.testing.assert_allclose(score.nll[:3], [1., 988., 1.])
        b = Batch(ids([0, 0]), ids([]), np.empty(0), np.empty((0, 1), np.float32))
        self.assertEqual(predict(b, np.zeros(1)).residual[0], 1.)
        value, grad = objective(np.array([2.]), b, ids([0]), np.array([-.1]), .3)
        self.assertAlmostEqual(value, .7)
        self.assertAlmostEqual(grad[0], .6)

    def test_residual_can_win_and_tie_break_is_global(self):
        b = Batch(ids([0, 1, 3]), ids([2, 7, 6]), np.log([.6, .25, .25]),
                  features([[-1], [0], [0]]), top=ids([2, 6]), high=np.log([.6, .25]),
                  residual_top=ids([1, 5]), residual_high=np.log([.3, .25]))
        f = predict(b, np.array([1000.]))
        np.testing.assert_equal(f.pred, [1, 5])
        self.assertTrue(f.observe(ids([1, 5]), np.log([.3, .25])).hit.all())
        for y, p in (([1, 5], [.2, .25]), ([3, 5], [.2, .25]), ([3, 8], [.35, .25])):
            with self.assertRaises(ValueError):
                f.observe(ids(y), np.log(p))

    def test_fp32_mass_and_target_correction(self):
        exact = np.log([.55, .45])
        lp = exact.copy()
        lp[1] = np.float32(lp[1])
        b = Batch(ids([0, 2]), ids([0, 1]), lp, features([[2], [1]]),
                  top=ids([0]), high=exact[:1], residual_top=ids([-1]), residual_high=np.array([-np.inf]))
        f = predict(b, np.ones(1))
        self.assertGreater(f.adjustment[0], 0)
        self.assertAlmostEqual(f.scale[0], 1 / np.exp(lp).sum())
        self.assertAlmostEqual(f.listed.sum(), 1.)
        self.assertEqual(f.residual[0], 0.)
        score = f.observe(ids([1]), exact[1:])
        expected = f.logz[0] - exact[1] - np.log(f.scale[0]) - f.delta[1]
        self.assertAlmostEqual(score.nll[0], expected, places=14)
        self.assertGreater(abs(score.nll[0] + np.log(f.listed[1])), 1e-10)
        for y, p in (([1], [.46]), ([3], [1e-16])):
            with self.assertRaises(ValueError):
                f.observe(ids(y), np.log(p))
        # A round-down in a near-certain adjusted score can put the exact target slightly above one.
        lp = np.log([.6, .4])
        lp[1] = np.float32(lp[1])
        b = Batch(ids([0, 2]), ids([0, 1]), lp, features([[-1], [1]]))
        score = predict(b, np.array([1e6])).observe(ids([1]), np.log([.4]))
        self.assertEqual(score.nll[0], 0.)
        self.assertTrue(score.clipped[0])

    def test_invalid_batches_and_scores(self):
        args = (ids([0, 2]), ids([1, 2]), np.log([.5, .2]), features([[1], [2]]))
        for i, bad in ((0, ids([0, 3])), (0, ids([1, 2])), (1, ids([1, 1])),
                       (1, ids([-1, 0])), (2, np.log([.7, .31])), (2, np.array([np.nan, -1.])),
                       (3, features([[1], [np.inf]])), (3, np.ones((2, 1)))):
            changed = list(args)
            changed[i] = bad
            with self.assertRaises(ValueError):
                Batch(*changed)
        rank = dict(top=ids([1]), high=np.log([.5]), residual_top=ids([0]), residual_high=np.log([.3]))
        for k, bad in (("top", ids([3])), ("high", np.log([.51])), ("residual_top", ids([2])),
                       ("residual_high", np.log([.31])), ("residual_high", None)):
            with self.assertRaises(ValueError):
                Batch(*args, **{**rank, k: bad})
        b = Batch(*args)
        with self.assertRaises(ValueError):
            predict(b, np.array([np.nan]))
        with self.assertRaises(ValueError):
            predict(b, np.zeros(1)).observe(ids([3]), np.log([.4]))
        with self.assertRaises(ValueError):
            fit(b, ids([1]), np.log([.5]), -.2)

    def test_fp64_reduction_across_blocks(self):
        n, k, d = 400, 40, 40
        X = np.ones((n*k, d), np.float32)
        b = Batch(ids(np.arange(n+1)*k), ids(np.tile(np.arange(k), n)),
                  np.full(n*k, -np.log(4*k)), X)
        self.assertTrue(np.shares_memory(b.X, X))
        value, grad = objective(np.zeros(d), b, ids(np.zeros(n)), np.full(n, -np.log(4*k)), 0.)
        self.assertAlmostEqual(value, np.log(4*k))
        np.testing.assert_allclose(grad, -.75, rtol=0., atol=2e-13)

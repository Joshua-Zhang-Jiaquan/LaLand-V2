"""Generated sparse-list students checked against finite grouped vocabularies."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import sketch_law as law
from list_student.training import fit, objective


def panel():
    rng = np.random.default_rng(57019)
    n, vocab, d = 29, 13, 7
    native = rng.dirichlet(np.ones(vocab), n)
    teacher = rng.dirichlet(np.ones(vocab), n)
    labels = rng.integers(vocab, size=n, dtype=np.int32)
    ptr, words = [0], []
    for j in range(n):
        words.extend(rng.permutation(vocab)[:j % 11])
        if j % 2 and len(words) > ptr[-1]:
            labels[j] = words[-1]
        ptr.append(len(words))
    ids = np.asarray(words, dtype=np.int32)
    row = np.repeat(np.arange(n), np.diff(ptr))
    x = rng.standard_normal((len(ids), d)).astype(np.float32)
    x[:, 0] = 1.
    batch = law.Batch(np.array(ptr, np.int32), ids, np.log(native[row, ids]), x)
    target = np.log(native[np.arange(n), labels])
    return batch, labels, target, teacher[row, ids], rng.normal(size=d)


def grouped_loss(theta, b, y, target, tau, l2, alpha):
    """Explicit cross entropy on each row including one extra residual atom."""
    total = 0.
    for i in range(b.n):
        j = slice(b.ptr[i], b.ptr[i+1])
        atoms = np.exp(b.logp[j])
        scale = 1. / max(1., sum(atoms))
        prior = np.append(scale * atoms, max(0., 1. - sum(atoms)))
        tilt = np.append(12. * np.tanh((b.X[j].astype(float) @ theta) / 12.), 0.)
        posterior = prior * np.exp(tilt)
        z = sum(posterior)
        posterior /= z
        truth = np.append(tau[j], 1. - sum(tau[j]))
        keep = truth > 0.
        ce = -truth[keep] @ np.log(posterior[keep])
        offset = -truth[keep] @ np.log(prior[keep])
        total += alpha * (ce - offset)
        if alpha < 1.:
            hard = np.log(z) - target[i]
            found = np.flatnonzero(b.words[j] == y[i])
            if len(found):
                hard -= np.log(scale) + tilt[found[0]]
            total += (1. - alpha) * max(hard, 0.)
    return total / b.n + .5 * l2 * np.dot(theta, theta)


def check_gradient(theta, batch, y, target, soft, l2, alpha):
    value, grad = objective(theta, batch, y, target, soft, l2, alpha)
    expected = grouped_loss(theta, batch, y, target, soft, l2, alpha)
    assert_allclose(value, expected, rtol=0., atol=3.e-14)
    rng = np.random.default_rng(7190)
    for _ in range(4):
        direction = rng.normal(size=len(theta))
        direction /= np.linalg.norm(direction)
        eps = 1.e-5
        args = batch, y, target, soft, l2, alpha
        high = grouped_loss(theta + eps*direction, *args)
        low = grouped_loss(theta - eps*direction, *args)
        assert_allclose(grad @ direction, (high-low)/(2.*eps), rtol=0., atol=2.e-9)


class Training(unittest.TestCase):
    def test_hard_branch_exact_including_fit(self):
        b, y, t, _, theta = panel()
        expected = law.objective(theta, b, y, t, .03)
        value, grad = objective(theta, b, y, t, None, .03, 0.)
        self.assertEqual(value.hex(), expected[0].hex())
        self.assertEqual(grad.tobytes(), expected[1].tobytes())
        baseline = law.fit(b, y, t, .03, maxiter=500)
        hard = fit(b, y, t, None, .03, 0.)
        self.assertTrue(hard.success)
        for attr in ("x", "jac", "fun", "nit", "status", "nfev"):
            assert_array_equal(getattr(hard, attr), getattr(baseline, attr))

    def test_grouped_ce_and_directional_derivatives(self):
        b, y, target, tau, theta = panel()
        for alpha in (.01, .5, .87, 1.):
            check_gradient(theta, b, y, target, tau, .004, alpha)
        # A native soft target has zero gradient at the native forecast.
        origin = np.zeros_like(theta)
        native = law.predict(b, origin).listed
        value, grad = objective(origin, b, None, None, native, 0., 1.)
        self.assertEqual(value, 0.)
        assert_array_equal(grad, 0.)

    def test_nonzero_teacher_is_stationary_and_keeps_residual(self):
        b, _, _, _, theta = panel()
        teacher = law.predict(b, theta)
        value, grad = objective(theta, b, None, None, teacher.listed, 0., 1.)
        self.assertLess(value, 0.)
        assert_array_equal(grad, 0.)
        native = law.predict(b, np.zeros_like(theta))
        # At the teacher the objective is minus KL on the list plus one tail.
        kl = teacher.listed @ np.log(teacher.listed / native.listed)
        kl += teacher.residual @ np.log(teacher.residual / native.residual)
        self.assertAlmostEqual(value, -kl / b.n, places=13)
        # List masses can be individually valid but inconsistent within a row.
        excess = teacher.listed.copy()
        excess[b.ptr[2]:b.ptr[3]] = .51
        self.assertRaises(ValueError, objective, theta, b, None, None, excess, 0., 1.)

    def test_clipped_hard_row_retains_soft_gradient(self):
        # Unlisted, then rounded-down near-certain target, then unclipped listed.
        ptr = np.array([0, 1, 3, 4], np.int32)
        ids = np.array([2, 0, 1, 1], np.int32)
        lp = np.log([.35, .6, .4, .45])
        lp[2] = np.float32(lp[2])
        b = law.Batch(ptr, ids, lp, np.array([[.1, 0], [-1, 0], [1, 0], [0, .3]], np.float32))
        y = np.array([3, 1, 1], np.int32)
        target = np.log([.45, .4, .45])
        tau = np.array([.7, .35, .5, .65])
        theta = np.array([14., .7])
        assert_array_equal(law.predict(b, theta).observe(y, target).clipped, [False, True, False])
        check_gradient(theta, b, y, target, tau, .002, .5)
        check_gradient(theta, b, None, None, tau, 0., 1.)
        hard = law.objective(theta, b, y, target, 0.)
        soft = objective(theta, b, None, None, tau, 0., 1.)
        mixed = objective(theta, b, y, target, tau, 0., .5)
        for i in (0, 1):
            assert_allclose(mixed[i], (hard[i] + soft[i]) / 2., atol=2.e-15, rtol=0.)

    def test_frozen_arrays_fit_and_label_isolation(self):
        b, y, target, tau, theta = panel()
        inputs = [a for a in vars(b).values() if isinstance(a, np.ndarray)]
        inputs.extend((y, target, tau, theta))
        before = [a.tobytes() for a in inputs]
        for a in inputs:
            a.setflags(write=False)
        for alpha in (.5, 1.):
            labels, scores = (y, target) if alpha < 1. else (object(), object())
            args = b, labels, scores, tau, .04, alpha
            initial, _ = objective(np.zeros_like(theta), *args)
            result = fit(*args)
            self.assertTrue(result.success, result.message)
            self.assertLess(result.fun, initial)
            value, grad = objective(result.x, b, y, target, tau, .04, alpha)
            self.assertEqual(value, result.fun)
            assert_array_equal(grad, result.jac)
            self.assertLess(np.abs(grad).max(), 1.e-6)
            self.assertFalse(fit(*args, maxiter=1).success)
        self.assertLess(result.fun, 0.)
        self.assertEqual([a.tobytes() for a in inputs], before)
        self.assertFalse(any(a.flags.writeable for a in inputs))

    def test_empty_and_mass_repaired_rows(self):
        b = law.Batch(np.zeros(3, np.int32), np.empty(0, np.int32), np.empty(0),
                      np.empty((0, 2), np.float32))
        value, grad = objective(np.array([2., 0.]), b, None, None, np.empty(0), .5, 1.)
        self.assertEqual(value, 1.)
        assert_array_equal(grad, [1., 0.])
        lp = np.log([.55, .45])
        lp[1] = np.float32(lp[1])
        b = law.Batch(np.array([0, 2], np.int32), np.arange(2, dtype=np.int32), lp,
                      np.array([[-1.], [2.]], np.float32))
        self.assertGreater(b._adjustment[0], 0.)
        check_gradient(np.array([.7]), b, None, None, np.array([.1, .9]), 0., 1.)
        self.assertRaises(ValueError, objective, np.ones(1), b, None, None,
                          np.array([.1, .89]), 0., 1.)

    def test_invalid_targets_and_settings(self):
        b, y, t, soft, theta = panel()
        for bad in (None, soft.astype(np.float32), soft[:-1], soft[:, None],
                    np.ma.array(soft, mask=True)):
            self.assertRaises(ValueError, objective, theta, b, y, t, bad, .1, .5)
        for value in (np.nan, np.inf, -1.e-16, 2.):
            bad = soft.copy()
            bad[0] = value
            self.assertRaises(ValueError, fit, b, y, t, bad, .1, .5)
        for bad in (True, np.nan, -1., 1.1, np.inf):
            self.assertRaises(ValueError, objective, theta, b, y, t, soft, .1, bad)
        for bad in (-.1, False, np.inf):
            self.assertRaises(ValueError, fit, b, y, t, soft, bad, .5)
        for opts in (dict(maxiter=0), dict(maxiter=501), dict(ftol=-1.), dict(gtol=np.nan)):
            self.assertRaises(ValueError, fit, b, y, t, soft, .1, .5, **opts)
        self.assertRaises(ValueError, objective, theta, b, None, None, soft, .1, .5)
        tiny = law.Batch(np.array([0, 1], np.int32), np.array([7], np.int32),
                         np.array([-1000.]), np.ones((1, 1), np.float32))
        self.assertRaises(ValueError, objective, np.ones(1), tiny, None, None,
                          np.array([1.e-20]), 0., 1.)
        self.assertEqual(objective(np.ones(1), tiny, None, None, np.zeros(1), 0., 1.)[0], 0.)

    def test_blocked_fp64_gradient(self):
        n, k, d = 400, 40, 40
        ids = np.tile(np.arange(k, dtype=np.int32), n)
        b = law.Batch(np.arange(n+1, dtype=np.int32) * k, ids, np.full(n*k, -np.log(4*k)),
                      np.ones((n*k, d), np.float32))
        value, grad = objective(np.zeros(d), b, np.zeros(n, np.int32), np.full(n, -np.log(4*k)),
                                np.full(n*k, .6/k), 0., .5)
        self.assertAlmostEqual(value, .5 * np.log(4*k))
        assert_allclose(grad, -.55, rtol=0., atol=2.e-13)

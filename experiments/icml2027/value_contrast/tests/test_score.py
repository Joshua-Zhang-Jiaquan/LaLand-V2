"""Tiny generated inputs only. Never open a captured feature or fit."""
from unittest import TestCase

import numpy as np

from neural_pairs import White
from value_contrast import decision
from value_contrast.__main__ import invariant
from value_contrast.score import Scalar, covariances, direction, encoders, feature, moments


class TestMaps(TestCase):
    def test_kernel(self):
        x = np.random.default_rng(1).normal(size=(3, 2, 16, 16))
        row = moments(x, False)
        self.assertEqual(row.shape, (3, 2, 136))
        for (a, b), (c, d) in zip(x, row):
            self.assertAlmostEqual(c @ d, np.square(a @ b.T).mean(), places=12)
        self.assertTrue(np.allclose(moments(x, True), x.mean(2)))
        self.assertTrue(np.array_equal(moments(x[:, :, ::-1], False), row))

    def test_residuals(self):
        x = np.random.default_rng(3).normal(size=(12, 2, 3))
        mu, w, b = covariances(x)
        self.assertTrue(np.allclose(mu, x.mean((0, 1))))
        self.assertTrue(np.allclose(w + b, np.cov(x.reshape(-1, 3).T, bias=True)))
        # Independent W via unordered pairwise differences.
        delta = [r[i] - r[j] for r in x.reshape(-1, 4, 2, 3)
                 for i in range(4) for j in range(i)]
        expected = sum(v.T @ v for v in delta) / (3 * 2 * 16)
        self.assertTrue(np.allclose(w, expected))
        permuted = x.reshape(-1, 4, 2, 3)[:, [2, 0, 3, 1], ::-1].reshape(x.shape)
        for a, c in zip((mu, w, b), covariances(permuted)):
            self.assertTrue(np.allclose(a, c))

    def test_generalized(self):
        w = np.diag([3., 1.])
        self.assertTrue(np.allclose(direction(w), [1., 0.]))
        self.assertTrue(np.allclose(direction(w, np.diag([100., 1.])), [0., 1.]))
        b = np.array([[.1, .25], [.25, 7.]])
        v = direction(w, b)
        a = b + .00005 * b.trace() * np.eye(2)
        self.assertTrue(np.allclose(w @ v, a @ v * (v @ w @ v) / (v @ a @ v)))
        self.assertAlmostEqual(np.linalg.norm(v), 1.)
        self.assertGreater(v[abs(v).argmax()], 0)

    def test_fixed_heads(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(24, 2, 16, 16)).astype('f4')
        x[:, 0, 4, 1] += np.tile([-1, -1, 1, 1], 6)
        x[:, 1, 13, 1] += np.tile([-1, 1, -1, 1], 6)
        y = np.tile([91, 90, 90, 91], 6)
        maps = encoders(White.fit(x), x)
        self.assertIs(maps['contrast'], maps['additive'])
        transfer = rng.normal(size=(7, 2, 16, 16)).astype('f4')
        for k, m in maps.items():
            h = Scalar.fit(m, k == 'additive', x, y)
            pin = h.fingerprint()
            z = invariant(h, transfer)
            self.assertEqual(z.shape, (7, 96))
            self.assertEqual(pin, h.fingerprint())
            score = m(x)
            f = feature(score, k == 'additive')
            self.assertTrue(np.array_equal(f[:, 0], score.mean(1) if k == 'additive'
                                           else score.prod(1)))
            self.assertAlmostEqual(np.square((f - h.mean) / h.scale).mean(), 1.)

    def test_reject(self):
        with self.assertRaises(ValueError):
            direction(np.eye(2))
        with self.assertRaises(ValueError):
            direction(np.diag([1., 2.]), np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            covariances(np.empty((9, 2, 16)))
        with self.assertRaises(ValueError):
            moments(np.zeros((4, 2, 1, 16)), False)
        with self.assertRaises(ValueError):
            moments(np.full((4, 2, 16, 16), np.nan), False)

    def test_primary(self):
        p = dict(minus_contrast={k: dict(ci95=[.01, .1]) for k in ('aligned', 'cross')},
                 scores=dict(contrast=dict(correct=96, nll=.8)))
        self.assertEqual(decision(p), dict(loss_advantage=True, majority=False, below_log_two=False))
        p['minus_contrast']['cross']['ci95'][0] = 0.
        self.assertFalse(decision(p)['loss_advantage'])

    def test_panel_sign_and_reference_guard(self):
        from value_contrast.__main__ import view
        from value_contrast import HEADS, OLD
        from neural_pairs.__main__ import panel
        from neural_views.table import _contrast

        # Every layout repeats the same four synthetic questions. A constant
        # logits control gives larger NLL than the direction-marked candidate.
        raw = np.zeros((192, 2, 16, 16), dtype="f4")
        labels = np.tile([1, 0, 0, 1], 48)
        raw[:] = (labels * 2. - 1.)[:, None, None, None]

        def dummy(x, use=False):
            z = np.zeros((len(x), 96))
            if use:
                z[:, 91] = x.mean((1, 2, 3))
                z[:, 90] = -z[:, 91]
            return z

        scores = []
        panel(scores, [], dummy(raw), labels + 90, True)
        expected = {k: scores[0] for k in OLD}
        heads = dict.fromkeys(HEADS, dummy)
        heads["contrast"] = lambda x: dummy(x, True)
        args = (heads, dict(raw=raw, labels=labels), np.arange(192), np.arange(12)[None])
        output, by_layout = view(*args, expected)
        delta = output["minus_contrast"]["aligned"]
        self.assertEqual((len(by_layout), delta["positive"]), (12, 12))
        _contrast(delta, scores[0]["nll"], output["scores"]["contrast"]["nll"])
        with self.assertRaises(ValueError):
            view(*args, {k: {} for k in OLD})

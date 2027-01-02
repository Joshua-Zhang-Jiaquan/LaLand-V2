"""End-to-end generated checks for the two frozen readers and the signed update."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import competition
import prefix_ridge as ridge
from prefix_ridge import scoring
import sketch_law as law
from signed_error import panel


class Episodes(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(462)
        self.x = ridge.normalize(r.uniform(-1., 1., (11, 7)))
        self.w = np.array([2, 1, 3, 2, 1, 2, 2, 0, 1, 0, 1], np.int32)
        self.ptr = np.arange(0, 15, 2, dtype=np.int32)
        self.words = np.tile(np.array([1, 0], np.int32), 7)
        f = r.normal(size=(14, 40)).astype(np.float32)
        f[:, 0] = 1.
        self.p = np.tile([.15, .45, .30, .10], (7, 1))
        self.native = np.log(self.p)
        ids = np.repeat(np.arange(7), 2)
        self.b = law.Batch(self.ptr, self.words, self.native[ids, self.words], f,
                           top=np.full(7, 1, np.int32), high=self.native[:, 1],
                           residual_top=np.full(7, 2, np.int32), residual_high=self.native[:, 2])
        self.once = competition.predict(self.b, r.normal(0., .1, 40), r.normal(0., .1, 1168), "once")
        self.coef = r.normal(0., .1, 56)
        self.heads = {k: r.normal(0., .12, 56) for k in panel.FITS}
        self.pane = panel.prepare(self.once, self.x, self.w, self.coef)

    def test_direction_and_offer_identity(self):
        p = self.pane
        ref, _ = ridge.trace(self.x, self.w, self.ptr, self.words, modes=("full",))
        assert_array_equal(p.ridge, ref["full"])
        for i, v in enumerate(p.directions, 4):
            gram = self.x[:i].T @ self.x[:i]
            g = .25 * np.eye(7) + (7 / max(i, 7)) * gram
            assert_allclose(g @ v, self.x[i], atol=2e-15, rtol=0.)
        e = scoring.predict(self.once, scoring.features(self.once, ref["full"]), self.coef)
        assert_array_equal(p.base.listed, e.listed)
        self.assertIs(p.base._batch, self.b)
        self.assertEqual(p.checks["eligible_rows"], 5)
        self.assertEqual(p.checks["eligible_entries"], 10)
        self.assertEqual(p.checks["active"], 2)
        self.assertTrue(all(not a.flags.writeable for a in p.signed.values()))

    def test_complete_distribution_and_observation(self):
        p = self.pane
        fs = p.forecasts(self.heads)
        self.assertEqual(set(fs), set("EDLWYPMA"))
        self.assertEqual(panel.shift_check(p, fs), 2)
        at = np.arange(7)
        target = self.native[at, p.labels]
        for mode in panel.FITS:
            forecast = fs[mode]
            samples = p.examples(mode, target)
            assert_array_equal(samples.listed, p.base.listed)
            assert_array_equal(samples.residual, p.base.residual)
            assert_array_equal(samples.loss, p.base.observe(p.labels, target).nll)
            logp = self.native.copy()
            logp[self.b._row, self.words] += forecast.delta
            dist = np.exp(logp)
            dist /= dist.sum(1, keepdims=True)
            obs = forecast.observe(p.labels, target)
            assert_allclose(obs.nll, -np.log(dist[at, p.labels]), atol=2e-14, rtol=0.)
            assert_array_equal(obs.pred, dist.argmax(1))
            value, grad = samples.objective(self.heads[mode])
            self.assertTrue(np.isfinite(grad).all())
            self.assertAlmostEqual(value, obs.nll.mean() +
                                   .5 * scoring.L2 * np.sum(self.heads[mode] ** 2), places=12)
        assert_array_equal(fs["A"].delta, scoring.predict(p.base, p.matrix("P"),
                                                          self.heads["M"]).delta)

    def test_observe_after_prediction(self):
        p = self.pane
        fs = p.forecasts(self.heads)
        for j in range(7):
            x, w = self.x.copy(), self.w.copy()
            x[5+j:] *= -1.
            w[4+j:] = (w[4+j:] + 2) % 4
            after = panel.prepare(self.once, x, w, self.coef)
            revised = after.forecasts(self.heads)
            for name, f in fs.items():
                g = revised[name]
                assert_array_equal(f.pred[:j+1], g.pred[:j+1])
                assert_array_equal(f.logz[:j+1], g.logz[:j+1])
                assert_array_equal(f.listed[:2*(j+1)], g.listed[:2*(j+1)])

    def test_fail_closed(self):
        for args in [(None, self.x, self.w), (self.once, self.x, self.w.astype(float)),
                     (self.once, self.x[:-1], self.w), (self.once, self.x[:6], self.w[:6])]:
            with self.assertRaises(ValueError):
                panel.prepare(*args, self.coef)
        with self.assertRaises(ValueError):
            self.pane.matrix("A")
        with self.assertRaises(ValueError):
            self.pane.forecasts(dict(**self.heads, E=self.coef))
        predictions = self.pane.forecasts(self.heads)
        predictions["A"] = predictions["P"]
        with self.assertRaises(ValueError):
            panel.shift_check(self.pane, predictions)

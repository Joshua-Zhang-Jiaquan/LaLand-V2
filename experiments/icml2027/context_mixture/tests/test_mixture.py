"""Generated inputs only. The document resampler here is independent of the runner."""

import itertools
import math
import unittest

import numpy as np

from context_mixture import ARMS, DRAWS, MAX_EXCESS, Predictor, TARGETS, panel, sequence_loss


class Mixture(unittest.TestCase):
    def test_prequential_identity_and_normalization(self):
        rng = np.random.default_rng(42)
        reader = Predictor()
        scores = []
        for _ in range(TARGETS):
            p, q = np.log(rng.dirichlet(np.ones(7), size=2))
            prev = reader.accepted
            prediction = reader.predict(p, q)
            self.assertEqual(reader.accepted, prev)
            np.testing.assert_array_equal(prediction, reader.predict(p, q))
            self.assertAlmostEqual(np.exp(prediction).sum(), 1, places=13)
            i = rng.integers(len(p))
            cost = reader.observe(-p[i], -q[i])
            self.assertAlmostEqual(cost, -prediction[i], places=13)
            scores.append((-p[i], -q[i], cost))
        s, l, observed = np.mean(scores, axis=0)
        self.assertAlmostEqual(sequence_loss(s, l), observed, places=13)
        with self.assertRaises(ValueError):
            reader.observe(1, 2)
        with self.assertRaises(ValueError):
            reader.predict(p, q)

    def test_prior_and_known_history(self):
        p, q = np.log([[0.9, 0.1], [0.2, 0.8]])
        for reverse in (False, True):
            a, b = (q, p) if reverse else (p, q)
            model = Predictor()
            self.assertAlmostEqual(np.exp(model.predict(a, b))[0], 0.55)
            self.assertAlmostEqual(model.observe(-a[0], -b[0]), -math.log(0.55))
            self.assertAlmostEqual(np.exp(model.predict(a, b))[0], (0.9**2 + 0.2**2) / 1.1)

    def test_huge_gap_and_return(self):
        model = Predictor()
        x = model.observe(0, 10000)
        y = model.observe(10000, 0)
        self.assertAlmostEqual(x + y, 10000)
        self.assertAlmostEqual(model.observe(0, 10000), math.log(2))
        x = np.asarray([0.0, 0.0, 4.0, 1.0])
        y = np.asarray([0.0, 1e6, 4.0, 0.0])
        np.testing.assert_allclose(sequence_loss(x, y), [0, MAX_EXCESS, 4, MAX_EXCESS])
        np.testing.assert_allclose(sequence_loss(y, x), sequence_loss(x, y))

    def test_joint_mass(self):
        # A mixture across whole paths differs from independent coin flips at each token.
        masses = []
        for path in itertools.product((0, 1), repeat=4):
            model = Predictor()
            loss = 0
            for i in path:
                loss += model.observe(-math.log([0.96, 0.04][i]), -math.log([0.1, 0.9][i]))
            masses.append(math.exp(-loss))
        self.assertAlmostEqual(sum(masses), 1.0)
        self.assertAlmostEqual(masses[0], (0.96**4 + 0.1**4) / 2)
        self.assertGreater(masses[0], 0.53**4)

    def test_fail_closed(self):
        for bad in (float("nan"), -0.5, float("inf")):
            m = Predictor()
            with self.assertRaises(ValueError):
                m.observe(bad, 2)
            self.assertEqual(m.accepted, 0)
            with self.assertRaises(ValueError):
                sequence_loss(0, bad)
        with self.assertRaises(ValueError):
            sequence_loss([1, 2], 1)
        with self.assertRaises(ValueError):
            Predictor().predict([-2, -2], [-1, -2])
        with self.assertRaises(ValueError):
            Predictor().predict(np.log([0.5, 0.5]), np.log([0.2, 0.3, 0.5]))

    def test_panel_integrity(self):
        v = {a: np.ones((40, 2)) for a in ARMS}
        p = panel(v, False)
        self.assertEqual(p["levels"]["F1"]["ties"], 40)
        self.assertFalse(p["beats_both"])
        self.assertFalse(p["extra_gain_supported"])
        self.assertEqual(p["targets"], 10240)
        self.assertEqual(p["simultaneous_radius"], 0)
        for bad in (
            {},
            dict(v, H1=np.ones((39, 2))),
            dict(v, H2=np.full((40, 2), np.nan)),
            dict(v, F4=v["F2"]),
        ):
            with self.assertRaises(ValueError):
                panel(bad, False)
        with self.assertRaises(ValueError):
            panel(v, True)
        self.assertEqual(panel({a: np.ones((256, 2)) for a in ARMS}, True)["targets"], 65536)

    def test_direct_bootstrap(self):
        x = np.arange(40)
        v = {
            a: np.stack([2 + x / 60, 2 + (39 - x) / 60 + i * 0.03], axis=1)
            for i, a in enumerate(ARMS)
        }
        got = panel(v, False)

        def direct(a):
            s, l = v[a].T
            w = -np.log((np.exp(-256 * s) + np.exp(-256 * l)) / 2) / 256
            return s - w, l - w

        g1, _ = direct("F1")
        g2, r2 = direct("F2")
        y = np.stack([g2, r2, g2 - g1], axis=1)
        rng = np.random.default_rng(42)
        trials = (
            sum(b[rng.integers(20, size=(DRAWS, 20))].mean(axis=1) for b in (y[:20], y[20:])) / 2
        )
        width = np.quantile(np.max(np.abs(trials - y.mean(axis=0)), axis=1), 0.95)
        self.assertAlmostEqual(got["simultaneous_radius"], width)
        for i, item in enumerate(got["comparisons"].values()):
            np.testing.assert_allclose(
                item["percentile"], np.percentile(trials[:, i], [2.5, 97.5]), atol=1e-14
            )
            np.testing.assert_allclose(
                item["simultaneous"], y[:, i].mean() + np.array([-width, width]), atol=1e-14
            )
        self.assertAlmostEqual(got["levels"]["F2"]["omit_three"], np.sort(g2)[:-3].mean())
        self.assertTrue(got["beats_both"])
        self.assertFalse(got["extra_gain_supported"])


if __name__ == "__main__":
    unittest.main()

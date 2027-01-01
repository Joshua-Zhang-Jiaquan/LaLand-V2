"""Small generated tensors only. No archived observations."""
from unittest import TestCase

import numpy as np

from value_geometry.__main__ import Geometry, Head, invariant, dictionary, passes
from value_contrast.score import moments, covariances


def fixture():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(4, 1, 2, 16, 16)).astype("f4").repeat(4, axis=1)
    pair = rng.normal(size=(2, 16)).astype("f4")
    x[:, :, 0, 3] = pair[[0, 0, 1, 1]]
    x[:, :, 1, 1] = pair[[0, 1, 0, 1]]
    return x.reshape(-1, 2, 16, 16), np.tile([91, 90, 90, 91], 4)


class TestGeometry(TestCase):
    def test_direct_metric_and_projection(self):
        x, _ = fixture()
        g = Geometry.fit(x)
        m = moments(g.axis.white(x), False)
        _, _, b = covariances(m)
        a = b + np.eye(136) * 1.e-4 * b.trace() / 136
        delta = m[:, 0] - m[:, 1]
        expected = (delta * np.linalg.solve(a, delta.T).T).sum(1)
        np.testing.assert_allclose(g.feature(x, "full")[:, 0], expected, rtol=2.e-8)
        row = g.diagnostics(x)
        proj = g.axis(x).sum(1).reshape(-1, 4)
        retained = np.square(proj - proj.mean(1, keepdims=True)).mean()
        retained /= g.axis.axis @ a @ g.axis.axis
        self.assertAlmostEqual(row["retained"]/retained, 1., places=7)
        self.assertLessEqual(row["retained"], row["total"] * (1 + 1.e-12))

    def test_independent_shuffles(self):
        x, y = fixture()
        g = Geometry.fit(x)
        for k in ("full", "novelty", "null"):
            h = Head.fit(g, k, x, y)
            out = invariant(h, x)
            self.assertEqual(out.shape, (16, 96))
            self.assertEqual(np.all(out == out[0]), k == "null")
        self.assertTrue(np.all(g.feature(x[:, [0, 0]], "full") == 0.))

    def test_novelty_success_and_failure(self):
        x, y = fixture()
        g = Geometry.fit(x)
        self.assertEqual(len(g.stable), 120)
        self.assertEqual(g.diagnostics(x)["one_each"], len(x))
        # Fresh vector names outside the training background.
        x[:, 0, 3] += 3.
        x[:, 1, 1] += 3.
        np.testing.assert_array_equal(g.feature(x, "novelty")[:, 0] == 0., y == 91)
        # One unseen filler can overturn even exact agreement.
        x[0, 0, 2] += 7.
        self.assertGreater(g.feature(x[:1], "novelty")[0, 0], 0.)
        # Stable answer symbols are indistinguishable from the background.
        x[:, 0, 3] = x[:, 0, 7]
        x[:, 1, 1] = x[:, 1, 10]
        self.assertTrue(np.all(g.feature(x[1:], "novelty") == 0.))

    def test_reject_and_threshold(self):
        x, _ = fixture()
        with self.assertRaises(ValueError):
            dictionary(x[:-1])
        with self.assertRaises(ValueError):
            dictionary(x.astype(float))
        panel = dict(scores=dict(full=dict(nll=.5, correct=140)),
                     effects={k: dict(ci95=[.01, .2]) for k in ("axis_full", "null_full")})
        self.assertTrue(passes(panel))
        panel["effects"]["null_full"]["ci95"][0] = 0.
        self.assertFalse(passes(panel))

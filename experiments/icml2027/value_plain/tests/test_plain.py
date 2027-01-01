"""Generated pages only. No source captures or archive reads."""
from unittest import TestCase
import numpy as np

from neural_pairs import White
from value_contrast.score import moments, covariances
from value_plain.__main__ import NEW, Plain, Readout, decision, invariant


class PlainTests(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.x = self.rng.normal(size=(12, 2, 16, 16)).astype("f4")
        self.pages = self.x.reshape(-1, 16, 16)
        self.g = Plain.fit(self.pages)

    def test_no_groups(self):
        with self.assertRaises(ValueError):
            Plain.fit(self.x)
        pages = self.pages[:-1]
        g = Plain.fit(pages)
        order = self.rng.random(pages.shape[:2]).argsort(-1)
        perm = np.take_along_axis(pages, order[..., None], axis=1)
        h = Plain.fit(self.rng.permutation(perm))
        for name in NEW:
            np.testing.assert_allclose(g.feature(self.x, name), h.feature(self.x, name),
                                       rtol=1.e-8, atol=1.e-10)

    def test_direct_distances(self):
        white = White.fit(self.x)
        for a, b in zip(self.g.slots, (white.mean, white.transform)):
            np.testing.assert_array_equal(a, b)
        for k in NEW:
            z = self.x.astype(float) if k == "raw" else white(self.x)
            m = moments(z, k == "first")
            delta = m[:, 0] - m[:, 1]
            if k in ("euclidean", "raw"):
                expected = np.square(delta).sum(1)
            else:
                cov = np.cov(m.reshape(-1, m.shape[-1]).T, bias=True)
                if k == "plain":
                    _, w, b = covariances(m)
                    np.testing.assert_allclose(cov, w + b, atol=1.e-12)
                    self.assertGreater(np.linalg.norm(w), 0.)
                if k == "diagonal":
                    cov = np.diag(cov.diagonal())
                reg = cov + .0001 * np.eye(len(cov)) * cov.trace() / len(cov)
                expected = (delta * np.linalg.solve(reg, delta.T).T).sum(1)
            np.testing.assert_allclose(self.g.feature(self.x, k)[:, 0], expected, rtol=1.e-8)

    def test_predictions(self):
        y = np.tile([91, 90, 90, 91], 3)
        fresh = self.rng.normal(size=(5, 2, 16, 16)).astype("f4")
        pin = self.g.fingerprint()
        for k in NEW:
            head = Readout.fit(self.g, k, self.x, y)
            logits = invariant(head, fresh)
            self.assertEqual(logits.shape, (5, 96))
            self.assertEqual(head.weight.size + head.bias.size, 192)
        self.assertEqual(self.g.fingerprint(), pin)

    def test_strict_rule(self):
        s = dict(scores=dict(plain=dict(nll=.3, correct=96)),
                 minus_plain=dict(null=dict(ci95=[0., .5]), full=dict(ci95=[.1, .4])))
        self.assertEqual(decision(s), dict(plain_loss="lower", beats_null=False,
                                          below_log_two=True, majority=False))
        for interval, outcome in (([-1., 0.], "unresolved"), ([-1., -.1], "higher")):
            s["minus_plain"]["full"]["ci95"] = interval
            self.assertEqual(decision(s)["plain_loss"], outcome)

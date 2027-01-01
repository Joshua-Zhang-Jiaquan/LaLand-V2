"""Data-independent reference checks."""
import unittest

import numpy as np
from neural_pairs import (RAW, POOLED, Head, White, feature, optimize)
from neural_pairs.__main__ import compare, loss, panel, predict


class Controls(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(719)
        self.x = rng.normal(size=(12, 2, 16, 16))
        self.y = np.tile([91, 90, 90, 91], 3)
        self.p = self.x.mean(2)

    def test_whitening_has_the_registered_ridge(self):
        m = White.fit(self.x)
        cov = np.cov(self.x.reshape(-1, 16).T, bias=True)
        w = m.transform
        np.testing.assert_allclose(w, w.T, atol=1e-14)
        expected = w @ (cov + np.eye(16)*np.trace(cov)/16*1e-4) @ w.T
        np.testing.assert_allclose(expected, np.eye(16), atol=1e-12)
        np.testing.assert_allclose(m(self.x).mean((0, 1, 2)), np.zeros(16), atol=1e-13)

    def test_explicit_slots(self):
        x, y = self.x[0]

        def sym(a, b):
            return (np.outer(a, b) + np.outer(b, a))/2

        z = self.x[:1]
        np.testing.assert_allclose(feature("add", z)[0], z.mean((0, 1, 2)))
        for name, expected in (
            ("squares", np.mean([np.outer(a,a) for a in [*x,*y]], axis=0)),
            ("aligned", np.mean([sym(a,b) for a,b in zip(x,y)], axis=0)),
            ("shifted", np.mean([sym(a,y[i-1]) for i,a in enumerate(x)], axis=0)),
            ("cross", np.mean([sym(a,b) for a in x for b in y], axis=0)),
        ):
            np.testing.assert_allclose(feature(name, z)[0], expected.ravel(), atol=1e-14)
        np.testing.assert_allclose(feature("cross", self.x),
                                   feature("pooled_pair", self.p), atol=1e-14)
        self.assertFalse(np.array_equal(feature("aligned", self.x),
                                        feature("shifted", self.x)))

    def test_pair_symmetry_and_assignment(self):
        for name in RAW + POOLED:
            if name == "shifted":
                continue
            a = self.x if name in RAW else self.p
            np.testing.assert_array_equal(feature(name, a), feature(name, a[:, ::-1]))
        other = self.x.copy()
        other[:, 1] = np.roll(other[:, 1], 4, 1)
        np.testing.assert_allclose(feature("cross", self.x), feature("cross", other), atol=1e-15)
        self.assertFalse(np.allclose(feature("aligned", self.x), feature("aligned", other)))

    def test_simultaneous_update(self):
        z = self.x[:4,0,0]
        y = self.y[:4]
        w, b = optimize(z, y)
        p = np.eye(96)[y] - 1/96
        np.testing.assert_allclose(w, z.T @ p, rtol=1e-15)
        np.testing.assert_allclose(b, p.sum(0), rtol=1e-15)
        self.assertEqual(w.shape, (16,96))

    def test_frozen_and_batch_independent(self):
        for name in RAW + POOLED:
            x = self.x if name in RAW else self.p
            w = White.fit(x[:8])
            h = Head.fit(name, w, x[:8], self.y[:8])
            key = h.fingerprint()
            z = feature(name, w(x[:8]))
            np.testing.assert_allclose(h.mean,z.mean(0))
            self.assertAlmostEqual(np.linalg.norm((z-h.mean)/h.scale)**2,8)
            logits = predict(h, x[8:])
            self.assertEqual(logits.shape,(4,96))
            other = x[8:].copy()
            other[1:] *= -20
            np.testing.assert_array_equal(logits[0], h(other)[0])
            self.assertEqual(h.fingerprint(), key)

    def test_paired_intervals(self):
        z = np.array([1.0, -2.0, 1.0])
        a = compare(z, np.array([[0]*3, [1]*3, [2]*3]))
        self.assertEqual((a["positive"], a["negative"]), (2,1))
        self.assertEqual(a["mean"], 0.)
        np.testing.assert_allclose(a["ci95"],[-1.85,1.])

    def test_full_vocabulary_edges_and_ties(self):
        y = np.tile([91,90,90,91],4)
        a, b = [], []
        z = np.eye(96)[y]
        panel(a, b, z, y, True)
        self.assertEqual(a[0]["correct"],16)
        self.assertEqual(a[0]["name_changes"]["double"]["changed"],0)
        self.assertEqual(a[0]["name_changes"]["single"]["both_correct"],16)
        z[:,1] = 10
        panel(a,b,z,y,True)
        self.assertEqual((a[1]["correct"],a[1]["strict"]), (0,16))
        panel(a,b,z*0,y,True)
        self.assertEqual((a[2]["correct"],a[2]["strict"]), (0,0))
        np.testing.assert_allclose(loss(z*0,y),np.log(96))

    def test_rejections(self):
        for name, source in (("unknown", self.x), ("pooled_add", self.x),
                             ("aligned", self.p), ("cross", self.x[:,:,:2])):
            with self.assertRaises(ValueError):
                feature(name, source)
        with self.assertRaises(ValueError):
            White.fit(self.p*0)
        with self.assertRaises(ValueError):
            optimize(self.p[:,0], self.y+100)

from unittest import TestCase
import numpy as np

from value_shift.__main__ import (Plain, Geometry, permutation, regroup, ranks, profile,
                                  invariant, Readout, standardized, decision)


class ShiftTests(TestCase):
    def test_shuffle(self):
        p = permutation()
        np.testing.assert_array_equal(np.sort(p), np.arange(768))
        for group in p.reshape(192, 4):
            self.assertEqual(len(set(group//4)), 4)
        self.assertEqual(sum(len(set(g % 4)) == 4 for g in p.reshape(-1, 4)), 17)

    def test_regroup(self):
        x = np.random.default_rng(1).normal(size=(16, 2, 16, 16)).astype("f4")
        g = Geometry.fit(x)
        p = Plain.fit(x.reshape(-1, 16, 16))
        ordered = regroup(p, x, np.arange(16))
        np.testing.assert_array_equal(ordered.feature(x, "plain"), g.feature(x, "full"))
        shuffled = regroup(p, x, np.arange(16).reshape(4, 4).T.flatten())
        self.assertFalse(np.array_equal(shuffled.second[1], g.root))
        h = Readout.fit(shuffled, "plain", x, np.tile([91, 90, 90, 91], 4))
        invariant(h, x)
        self.assertAlmostEqual(standardized(h, x).std(), 1.)

    def test_local_ranks(self):
        y = np.tile([91, 90, 90, 91], 2)
        z = np.array([1., 0., 0., 1., 10., 9., 9., 10.])
        for sign, auc, within in [(1, .75, 1.), (-1, .25, 0.), (0, .5, .5)]:
            pooled, matched = ranks(z, sign, y)
            self.assertEqual(pooled, auc)
            np.testing.assert_array_equal(matched, [within]*2)
        np.testing.assert_array_equal(ranks(np.array([2., 1., 0., 1.]), 1, y[:4])[1], [.875])
        with self.assertRaises(ValueError):
            ranks(z, 1, np.full(8, 91))

    def test_scale_and_loss(self):
        # Perfect ranks, wrong operating point, extreme loss.
        z = np.array([1001., 1000., 1000., 1001.])
        y = np.array([91, 90, 90, 91])
        logits = np.full((4, 96), -100.)
        logits[:, 90], logits[:, 91] = 0., z
        s, _, _ = profile(logits, y, z, 1, (-1., 1.))
        self.assertEqual((s["matched"], s["auc"], s["outside"]), (1., 1., 4))
        self.assertEqual((s["nll"], s["outside_loss"], s["binary"]), (500., 500., 500.))
        logits[:, 0] = 2000.
        t, _, _ = profile(logits, y, z, 1, (-1., 1001.))
        self.assertEqual((t["non_answer"], t["outside"]), (4, 0))
        self.assertAlmostEqual(t["binary"] + t["other"], t["nll"])

    def test_rule(self):
        row = dict(ci95=[.5, 1.])
        x = dict(replica=dict(unseen=dict(stats=dict(plain=row))))
        for lo, hi, label in ((.5, 1., "unresolved"), (0., .4, "reversed"), (.7, 1., "above chance")):
            row["ci95"] = [lo, hi]
            self.assertEqual(decision(x), label)

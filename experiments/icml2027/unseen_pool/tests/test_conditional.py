"""Full-vocabulary enumeration, near-empty tails, isolation and failure tests."""

from dataclasses import replace
import unittest

import numpy as np

from history_profile import bucket
from sketch_clock.tests.generated import fixture, trace as generated
from sketch_prefix import mutate
from unseen_pool import build, invariant
from unseen_pool.conditional import partition


def missing(r):
    return np.array([1. - np.exp(row[:n], dtype=np.float64).sum()
                     for row, n in zip(r["dictionary"], r["nknown"], strict=True)])


class TestPartition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.h, _, t, w, base = fixture()
        # Give the dense oracle a nonempty residual of new IDs after every top-15
        # choice. Keep the original 96-ID case as a separate rounding check.
        extras = np.broadcast_to(base.min(axis=1, keepdims=True), (256, 17))
        combined = np.concatenate((base, extras), axis=1)
        cls.lp = combined - np.log(np.exp(combined).sum(1))[:, None]
        cls.trace = generated(cls.x, cls.lp)
        cls.tail = missing(cls.trace)
        rng = np.random.default_rng(179)
        cls.weights = t, w["S"], *(rng.normal(scale=.2, size=1168) for _ in range(3))
        cls.panel = build(cls.x, cls.h, cls.trace, cls.tail, *cls.weights)

    def test_all_atoms(self):
        loss, hit, group, first, radius = self.panel.observe(self.x, self.trace)
        self.assertTrue(np.array_equal(first, bucket(self.x) == 3))
        self.assertEqual(int(first.sum()), 13)
        present = set(map(int, self.x[:-256]))
        seen = np.zeros_like(self.lp, bool)
        for i, y in enumerate(self.x[-256:]):
            seen[i, list(present)] = True
            present.add(int(y))
        for key, f in self.panel.laws.items():
            state = self.panel.splits[key[0]]
            b = state.batch
            prob = np.exp(self.lp)
            # Enumerate all 113 atoms. A known but unlisted ID gets its rounded
            # stored probability. Rescale only the unlisted new pool to the residual.
            mask = np.zeros_like(seen)
            mask[b._row, b.words] = True
            listed_new = state.new
            np.testing.assert_array_equal(listed_new, ~seen[b._row, b.words])
            known = ~mask & seen
            prob[known] = np.exp(self.lp[known].astype(np.float32).astype(np.float64))
            prob[b._row, b.words] = np.exp(b.logp + f.delta) * b._scale[b._row]
            unlisted = ~mask & ~seen
            residual = b._rest - (prob * known).sum(1)
            assigned = (prob * unlisted).sum(1)
            self.assertTrue((assigned > 0.).all())
            factor = residual / assigned
            prob *= np.where(unlisted, factor[:, None], 1.)
            prob /= prob.sum(axis=1, keepdims=True)
            p, lo, hi = state.probabilities(f)
            np.testing.assert_allclose((prob * ~seen).sum(1), p, atol=2.e-12, rtol=0.)
            exact = np.exp(self.lp)
            exact[b._row, b.words] = np.exp(b.logp + f.delta) * b._scale[b._row]
            exact_new = (exact * ~seen).sum(1) * np.exp(-f.logz)
            # Exact dictionary precision may change the fixed residual by a few ULPs.
            self.assertTrue(np.all(exact_new <= hi + 2.e-12))
            self.assertTrue(np.all(exact_new >= lo - 2.e-12))
            index = np.flatnonzero(first)
            np.testing.assert_allclose(group[key][first], -np.log(p[first]), atol=2.e-12, rtol=0.)
            self.assertFalse(group[key][~first].any() or radius[key][~first].any())
            self.assertTrue((radius[key] >= 0.).all())
            full = -np.log(prob[index, self.x[-256:][first]])
            self.assertTrue(np.all(abs(full - loss[key][first]) < 2.e-5))
            self.assertTrue(np.array_equal(hit[key], f.pred == self.x[-256:]))

    def test_exhausted_unlisted_group(self):
        x, h, trace, _, _, lp = fixture()
        run = build(x, h, trace, missing(trace), *self.weights)
        for width, s in run.splits.items():
            # In these rows every new ID is listed. An FP32 dictionary can still
            # leave positive roundoff. The interval must enclose the exact zero.
            n = 96 - trace["nknown"] - s.batch._sum(s.new.astype(float))
            none = n == 0
            self.assertEqual(int(none.sum()), 31)
            self.assertTrue((s.lower[none] == 0.).all())
            self.assertTrue((s.upper[none] >= s.tail[none]).all())
            self.assertTrue(s.tail[none].max() > 0.)
            f = run.laws[width, "U"]
            _, lo, hi = s.probabilities(f)
            exact = s.batch._sum(f.listed * s.new)
            self.assertTrue((lo[none] <= exact[none]).all())
            self.assertTrue((exact[none] <= hi[none]).all())

    def test_rank_changes_within_new(self):
        loss, _, group, first, _ = self.panel.observe(self.x, self.trace)
        raw = loss[16, "B"][first] - loss[16, "U"][first]
        g = group[16, "B"][first] - group[16, "U"][first]
        self.assertGreater(float(abs(raw - g).max()), 1.e-8)
        for width in (4, 16):
            b = self.panel.splits[width].batch
            self.assertTrue(b._rest.min() > 0.)
            self.assertTrue(np.any(~np.isin(self.x[-256:][first], b.words[:15])))

    def test_causal_edit(self):
        for i in (0, 31, 255):
            x, h, trace = mutate(self.x, self.h, self.trace, i)
            second = build(x, h, trace, missing(trace), *self.weights)
            self.assertLessEqual(invariant(self.panel, second, i), 2.e-12)

    def test_no_outcome_fields(self):
        trace = dict(self.trace)
        del trace["target"], trace["y"]
        run = build(self.x, self.h, trace, self.tail, *self.weights)
        self.assertLessEqual(invariant(self.panel, run, 255), 2.e-12)

    def test_mutations(self):
        s = self.panel.splits[4]
        with self.assertRaises(ValueError):
            partition(self.x, self.trace, s.batch, self.tail + .001)
        with self.assertRaises(ValueError):
            s.probabilities(self.panel.laws[16, "B"])
        f = self.panel.laws[4, "U"]
        with self.assertRaises(ValueError):
            s.probabilities(replace(f, logz=f.logz + .1))
        with self.assertRaises(ValueError):
            s.observe(f, np.zeros(256), np.zeros(256))
        with self.assertRaises(ValueError):
            self.panel.observe(self.x[::-1], self.trace)

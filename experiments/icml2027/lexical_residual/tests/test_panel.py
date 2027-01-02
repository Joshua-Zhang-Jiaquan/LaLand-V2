"""Synthetic parity of the offset, alternate proposals and the continuation cut."""
from unittest import TestCase

import numpy as np

import sketch_local
from sketch_law import Batch
from sketch_trial import training as original
from sketch_trial.projection import Transform
from sketch_trial.tests.test_features import capture, frequency

from lexical_residual import ARMS, FOLDS, opposite, panel, training


class PerHistory(TestCase):
    @classmethod
    def setUpClass(cls):
        r = np.random.default_rng(5811)
        cls.ids = r.integers(0, 70, size=16384, dtype=np.uint32)
        cls.h = r.normal(size=(256, 640)).astype(np.float32)
        v = r.normal(size=(256, 70))
        cls.lp = v - np.log(np.exp(v).sum(1, keepdims=True))
        cls.trace = capture(cls.ids, cls.lp)
        fit = Transform(np.zeros(64), np.full(64, 25.), frequency())
        slots = (np.arange(248070, dtype=np.uint32) % 4096).astype(np.uint16)
        table = r.integers(-1200, 1200, (3, 4096, 64), dtype=np.int16)
        cls.theta = r.normal(scale=.25, size=40)
        cls.args = fit, slots, table, cls.theta
        cls.beta = {k: r.normal(size=6) for k in ARMS}
        slim = {k: cls.trace[k] for k in sketch_local.FIELDS}
        cls.data = panel.prepare(cls.ids, cls.h, slim, *cls.args)
        cls.f = cls.data.forecast(cls.beta)

    def test_zero_recovery_and_scoring(self):
        results = self.f.observe(self.ids, self.trace)
        count = self.data.counts
        self.assertGreater(np.count_nonzero(count), 0)
        self.assertGreater(np.count_nonzero(count == 0), 0)
        self.assertLessEqual(self.data.maximum, 1.e-12)
        self.assertEqual(tuple(results), panel.PATHS)
        for k, law in self.f.forecasts.items():
            self.assertTrue(law._batch is self.data.proposal.batch)
            np.testing.assert_array_equal(law.delta[count == 0], self.data.baseline.delta[count == 0])
            self.assertTrue(np.isfinite(results[k].nll).all())
        self.assertTrue((self.f.forecasts["F"].delta != self.f.forecasts["A"].delta).any())
        ident = self.data.forecast(dict.fromkeys(ARMS, np.zeros(6)))
        for f in ident.forecasts.values():
            for field in ("listed", "residual", "logz", "pred", "delta"):
                np.testing.assert_array_equal(getattr(f, field), getattr(self.data.baseline, field))

    def test_future_edits(self):
        for col in (0, 31, 255):
            x = self.ids.copy()
            x[-256 + col:] = (x[-256 + col:] + 7) % 70
            h = self.h.copy()
            h[col+1:] *= -1
            score = self.lp.copy()
            score[col+1:] = score[col+1:, ::-1]
            changed = panel.prepare(x, h, capture(x, score), *self.args).forecast(self.beta)
            self.assertLessEqual(panel.compare(self.f, changed, col), 1.e-11)

    def test_missing_or_wrong_inputs(self):
        with self.assertRaises(ValueError):
            panel.prepare(self.ids, np.zeros((4096, 640), np.float32), self.trace, *self.args)
        with self.assertRaises(ValueError):
            self.data.forecast({"aligned": self.beta["aligned"]})
        with self.assertRaises(ValueError):
            self.f.observe(self.ids, dict(self.trace, fingerprint="different"))


class Folds(TestCase):
    def test_distinct_lexical_offsets(self):
        for i in range(192):
            training_fold = FOLDS[opposite(i)]
            self.assertNotIn(i, training_fold)
            self.assertEqual(set(training_fold), set(range(1 - i % 2, 192, 2)))
        self.assertTrue(all(opposite(i) == "L" for i in range(192, 240)))
        for bad in (True, 3., 240, -1):
            with self.assertRaises(ValueError):
                opposite(bad)

    def test_fit_uses_only_selected_rows(self):
        y = np.arange(256, dtype=np.int32) % 16
        lp = np.full(256, -np.log(16.))
        blank = Batch(np.arange(257, dtype=np.int32) * 15,
                      np.tile(np.arange(15, dtype=np.int32), 256),
                      np.repeat(lp, 15), np.zeros((3840, 40), np.float32))

        def rows(which):
            for i in FOLDS[which]:
                yield original.TrainingRow(i, "L", "", blank, y, lp)
        with self.assertRaises(ValueError):
            training.fit_fold(rows("L_odd"), "L_even")
        fitted, info = training.fit_fold(rows("L_even"), "L_even")
        np.testing.assert_array_equal(fitted, np.zeros(40))
        self.assertEqual(info["positions"], 96 * 256)
        self.assertNotIn("L_even", original.FITS)
        z = np.zeros((3840, 6))
        e = training.Example(0, "L_even", blank, np.zeros(3840), z, y, lp, "aligned")
        with self.assertRaises(ValueError):
            training.combine([e], "aligned")
        with self.assertRaises(ValueError):
            training.combine([], "control")

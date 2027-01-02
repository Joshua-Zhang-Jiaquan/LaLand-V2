"""Generated trials for folding, generation, fitting and release checks."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from sketch_index import VOCAB
from sketch_law import Batch
from sketch_trial.evaluate import evaluate, summarize_controls, zero_audit
from sketch_trial.features import FEATURES
from sketch_trial.projection import Transform
from sketch_trial.tests.test_features import capture, fixture
from sketch_trial.training import (TRAIN, VALIDATION, FITS, checksum, combine, feedback_name,
                                    generate, optimize)


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        words, _, lp = fixture()
        cls.x = words
        cls.r = capture(words, lp)
        cls.states = np.random.default_rng(43).normal(size=(len(words), 640)).astype(np.float32)
        cls.t = Transform(np.zeros(64), np.full(64, 12.), np.zeros(VOCAB))
        cls.b = np.zeros(len(FEATURES))
        cls.rows, _ = generate(0, words, cls.states, cls.r, cls.t)

    def test_splits(self):
        self.assertEqual(len(set(TRAIN)), 192)
        self.assertEqual(len(set(VALIDATION)), 48)
        self.assertFalse(set(TRAIN) & set(VALIDATION))
        for i in TRAIN:
            other = FITS[feedback_name(i)]
            self.assertNotIn(i, other)
            self.assertEqual(other, TRAIN[1 - i % 2::2])
        for i in VALIDATION:
            self.assertEqual(feedback_name(i), "S")
        for i in (-1, True, 240):
            with self.assertRaises(ValueError):
                feedback_name(i)
        with self.assertRaises(ValueError):
            generate(192, self.x, self.states, self.r, self.t)
        with self.assertRaises(ValueError):
            generate(0, self.x, self.states, self.r, self.t, first={"S": self.b})

    def test_feedback_is_out_of_fold(self):
        a = {"S_even": np.full(len(FEATURES), np.nan), "S_odd": self.b}
        rows, changed = generate(0, self.x, self.states, self.r, self.t, first=a)
        self.assertEqual(rows["F"].source, "S_odd")
        self.assertGreaterEqual(changed, 0)
        for arm in "FR":
            with self.assertRaises(ValueError):
                replace(rows[arm], source="S_even").validate()
        with self.assertRaises(ValueError):
            generate(1, self.x, self.states, self.r, self.t, first=a)

    def test_packing_and_small_fit(self):
        a = self.rows["S"]
        b = replace(a, index=1)
        with patch.dict(FITS, {"S": (0, 1)}):
            batch, y, lp = combine([a, b], "S")
            self.assertEqual(batch.n, 512)
            np.testing.assert_array_equal(batch.X, np.tile(a.batch.X, (2, 1)))
            np.testing.assert_array_equal(y, np.tile(a.y, 2))
            np.testing.assert_array_equal(lp, np.tile(a.logp, 2))
            for seq in ([a], [a, a], [a, b, b], [b, a], [self.rows["L"], b]):
                with self.assertRaises(ValueError):
                    combine(seq, "S")
            theta, info = optimize(iter([a, b]), "S")
            self.assertEqual(checksum(theta), info["coefficients"])
            self.assertLess(info["loss"], -a.logp.mean())
            self.assertEqual(info["positions"], 512)
            with self.assertRaisesRegex(ValueError, "did not converge"):
                optimize(iter([a, b]), "S", maxiter=1)

    def test_zero_corrections(self):
        weights = {k: self.b for k in "LSFR"}
        paths, controls = evaluate(self.x, self.states, self.r, self.t, weights)
        for k, (score, flags) in paths.items():
            np.testing.assert_allclose(score.nll, -self.r["target"], rtol=0., atol=2.e-6)
            self.assertTrue(np.array_equal(score.pred, self.r["pred"]))
            self.assertFalse((flags["reserved"] & flags["offered"]).any())
            self.assertEqual(controls["controls"][k]["native_ties"], 0)
        combined = summarize_controls([controls, controls])
        self.assertEqual(combined["answers"], 512)
        self.assertEqual(combined["changed_addresses"], 2*controls["changed_addresses"])

    def test_native_tie_audit(self):
        b = Batch(np.array([0, 2], np.int32), np.array([5, 2], np.int32),
                  np.log(np.full(2, .3)), np.zeros((2, len(FEATURES)), np.float32),
                  top=np.array([5], np.int32), high=np.log(np.array([.3])),
                  residual_top=np.array([8], np.int32), residual_high=np.log(np.array([.2])))
        x = zero_audit(b, b._top, b._high, b._top)
        self.assertEqual(x["native_ties"], 1)
        self.assertEqual(x["rounding_changes"], 0)

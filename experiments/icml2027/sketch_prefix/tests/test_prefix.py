from dataclasses import replace
import unittest

import numpy as np

from sketch_clock.tests.generated import fixture
from sketch_prefix import PIVOTS, audit, compare, forecasts, inputs, mutate


class TestChallenge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, b, r, t, w, _ = fixture()
        cls.args = x, b, r, t, w

    def test_edit_and_drop(self):
        x, b, r, _, _ = self.args
        for i in PIVOTS:
            z, h, q = mutate(x, b, r, i)
            k = len(x) - 256 + i
            self.assertEqual(set(q), set(inputs(x, b, r)[2]))
            self.assertNotIn("target", q)
            self.assertNotIn("y", q)
            self.assertTrue(np.array_equal(z[:k], x[:k]))
            self.assertTrue(np.array_equal(h[:k+1], b[:k+1]))
            self.assertNotEqual(z[k], x[k])
            self.assertIn(z[k], x[:k])
            self.assertEqual(len(q["words"]), r["nknown"][i])
            self.assertTrue(np.array_equal(q["pred"][:i+1], r["pred"][:i+1]))
            self.assertTrue(np.all(q["nknown"][i:] == len(q["words"])))
            self.assertFalse(np.shares_memory(q["dictionary"], r["dictionary"]))
            self.assertFalse(np.shares_memory(z, x))

    def test_four_forecasts(self):
        out = audit(*self.args)
        self.assertEqual(out["mutations"], 7)
        self.assertEqual(out["comparisons"], 4 * sum(i+1 for i in PIVOTS))
        self.assertLessEqual(out["maximum_error"], 2.e-12)

    def test_changed_prediction_rejected(self):
        x, b, r, t, w = self.args
        plain = forecasts(x, b, r, t, w)
        edit = forecasts(*mutate(x, b, r, 31), t, w)
        proposal, score = edit["R"]
        delta = score.delta.copy()
        delta[proposal.batch.ptr[31]] += 1.e-5
        edit["R"] = proposal, replace(score, delta=delta)
        with self.assertRaisesRegex(ValueError, "changed delta"):
            compare(plain, edit, 31)
        # The change at 31 is still downstream of the earlier comparison.
        compare(plain, edit, 30)

    def test_bad_pivots(self):
        for pivots in ((), (True,), (-1,), (256,), (2, 1), (1, 1)):
            with self.assertRaises(ValueError):
                audit(*self.args, pivots=pivots)
        x, b, r, _, _ = self.args
        with self.assertRaises(ValueError):
            mutate(x, b, r, 256)

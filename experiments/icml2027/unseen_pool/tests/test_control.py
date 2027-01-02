"""Generated null for unseen conditional probabilities with shared linear read weights."""

from dataclasses import replace
import unittest

import numpy as np

from prefix_ridge import panel, scoring
from sketch_clock.tests.generated import fixture
from unseen_pool import build
from unseen_pool.control import check


class TestControl(unittest.TestCase):
    def test_shared_coefficients(self):
        w, h, r, t, theta, _ = fixture()
        tail = np.array([1. - np.exp(row[:n], dtype=np.float64).sum()
                         for row, n in zip(r["dictionary"], r["nknown"], strict=True)])
        rng = np.random.default_rng(812)
        heads = [rng.normal(size=1168) * .07 for _ in range(3)]
        ref = build(w, h, r, tail, t, theta["S"], *heads)
        p = panel.prepare(w, h, r, t, theta["S"], heads[0])
        pred = p.forecasts({k: rng.normal(size=scoring.DIM) * .15 for k in scoring.ARMS})
        out = check(w, r, tail, p, pred, ref)
        self.assertEqual(out["targets"], 13)
        self.assertGreater(out["entries"], 0)
        self.assertLessEqual(out["error"], 2.e-12)
        self.assertFalse(np.array_equal(pred["T"].logz, pred["A"].logz))
        altered = pred["P"].delta.copy()
        altered[:] += .01
        with self.assertRaises(ValueError):
            check(w, r, tail, p, dict(pred, P=replace(pred["P"], delta=altered)), ref)
        with self.assertRaises(ValueError):
            check(w, r, tail, p, dict(pred, P=pred["E"]), ref)

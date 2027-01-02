"""Reconstruct the selected comparison and test public integrity failures."""

from copy import deepcopy
import unittest

import numpy as np

from mixture_transfer.audit import CHOSEN, reconcile, records, render
from mixture_transfer.combine import losses


class Audit(unittest.TestCase):
    def test_published_comparisons(self):
        rows = records()
        validation, scores, tests = reconcile(*rows)
        k = tests[CHOSEN + " vs contextual"]
        self.assertEqual(k["wins"], 55)
        self.assertEqual(k["losses"], 9)
        self.assertAlmostEqual(scores[CHOSEN], 2.6219997047725085)
        self.assertAlmostEqual(k["mean"], .01823981764860695)
        self.assertLess(validation[CHOSEN], validation["credit.final.constant3"])
        self.assertGreater(scores[CHOSEN], scores["credit.final.constant3"])
        self.assertIn("25% | 3.600582 | 2.622000", render())

    def test_reject_changed_aggregates(self):
        docs = records()
        key = CHOSEN + " vs contextual"
        for field in ("mean", "wins", "without_best", "p", "holm", "adjusted", "meets"):
            rows = deepcopy(docs)
            x = rows[1]["comparisons"][key]
            x[field] = not x[field] if field == "meets" else x[field] + 1.
            with self.assertRaises(ValueError):
                reconcile(*rows)
        rows = deepcopy(docs)
        rows[0]["validation"]["credit.final.constant3"] -= .01
        with self.assertRaises(ValueError):
            reconcile(*rows)
        rows = deepcopy(docs)
        rows[1]["comparisons"].pop(key)
        with self.assertRaises(ValueError):
            reconcile(*rows)
        rows = deepcopy(docs)
        rows[1]["means"]["native"] += .02
        with self.assertRaises(ValueError):
            reconcile(*rows)

    def test_probability_mixture_not_loss_average(self):
        rng = np.random.default_rng(215)
        a, b = rng.dirichlet(np.ones(9), size=(2, 100))
        tab = np.stack([losses(-np.log(x), -np.log(y)) for x, y in zip(a, b)])
        np.testing.assert_allclose(np.exp(-tab).sum(1), 1., atol=2.e-14, rtol=0.)
        np.testing.assert_allclose(np.exp(-tab[:, :, 2]), .75*a + .25*b, atol=2.e-14, rtol=0.)
        self.assertGreater(np.mean(-.75*np.log(a) - .25*np.log(b) - tab[:, :, 2]), 0.)
        self.assertTrue(np.isfinite(losses(np.array([1001.]), np.array([2001.]))).all())

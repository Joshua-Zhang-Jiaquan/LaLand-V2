"""Generated only. The grouped reader has 62 slots plus two residual groups."""

import math
import unittest
from types import SimpleNamespace

import numpy as np

from mass_feedback.groups import Forecast, Observation, collapse
from mass_feedback.replay import READERS, document, summarize


def base():
    # Novel has an internal maximum of .125 and total .25. Two listed
    # words tie it, and so does the other-seen winner after weighting.
    p = np.zeros((4, 64))
    p[:, [0, 1, 2, 63]] = [.25, .125, .125, .50]
    peak = p.copy()
    peak[:, [0, 63]] = .125
    order = np.full(p.shape, 99, int)
    order[:, [0, 1, 2, 63]] = [-1, 20, 5, 16]
    target = np.array([0, 1, 2, 63])
    hit = np.zeros(p.shape, bool)
    hit[np.arange(4), target] = True
    group = SimpleNamespace(mass=p, peak=peak, ordinal=order, hit=hit,
                            target=target, cost=-np.log(np.full(4, .125)))
    ids = np.full((4, 62), -1)
    ids[:, :2] = [20, 5]
    return group, ids


def scenario():
    x, ids = base()
    shift = np.zeros_like(x.mass)
    shift[1, [1, 2]] = np.log(2.)
    shift[2, 2] = np.log(2.)
    shift[3, -1] = np.log(2.)
    expected = x.cost + np.log(np.array([1., 1.25, 1.125, 1.5])) - shift[np.arange(4), x.target]
    return x, ids, shift, (expected, np.array([True, False, True, True]))


class TestGroups(unittest.TestCase):
    def test_retains_order_and_answers(self):
        x, ids, shift, pair = scenario()
        f, a = collapse(x, shift, ids, pair)
        np.testing.assert_array_equal(f.priority, [[5, 16, -1]] * 4)
        np.testing.assert_array_equal(a.original, [2, 0, 0, 1])
        np.testing.assert_array_equal(a.group, [2, 0, 0, 1])
        np.testing.assert_allclose(f.mass.sum(1), 1., rtol=0, atol=1e-15)
        np.testing.assert_allclose(f.mass[1], [.4, .4, .2], rtol=0, atol=1e-15)
        nll, top, between, novelty = document(f, a, "original")
        np.testing.assert_array_equal(nll, pair[0])
        np.testing.assert_array_equal(top, pair[1])
        np.testing.assert_array_equal(novelty, f.mass[:, 2])
        self.assertLess(abs(between[0] + math.log(.25)), 1.e-14)

    def test_unknowns_and_absent_slots(self):
        x, ids, shift, pair = scenario()
        with self.assertRaises(ValueError):
            collapse(x, shift, ids, (np.nextafter(pair[0], np.inf), pair[1]))
        with self.assertRaises(ValueError):
            collapse(x, shift, ids, (pair[0], ~pair[1]))
        ids[0, 0] = -1
        with self.assertRaises(ValueError):
            collapse(x, shift, ids, pair)
        ids[0, 0] = 20
        x.peak[3, -1] = 1.
        with self.assertRaises(ValueError):
            collapse(x, shift, ids, pair)

    def test_document_transition_and_reset(self):
        x, ids, shift, pair = scenario()
        f, a = collapse(x, shift, ids, pair)
        first = document(f, a, "tree")
        second = document(f, a, "tree")
        for s, t in zip(first, second, strict=True):
            np.testing.assert_array_equal(s, t)
        final = a.group.copy()
        final[-1] = 0
        changed = Observation(final, a.correct, a.loss, a.original)
        np.testing.assert_array_equal(document(f, changed, "tree")[-1], first[-1])
        self.assertEqual(first[-1][0], document(f, a, "static")[-1][0])

    def test_full_generated_family(self):
        x, ids, shift, pair = scenario()
        f, a = collapse(x, shift, ids, pair)

        def panel(x):
            return np.stack([np.roll(np.concatenate([x]*64), i//4, axis=0) for i in range(64)])

        pair = Forecast(*(panel(x) for x in f)), Observation(*(panel(x) for x in a))
        data = dict.fromkeys(READERS, pair)
        history = np.where(pair[1].group == 2, 3, 1)
        answer = summarize(data, history)
        self.assertEqual(len(answer["effects"]), 10)
        self.assertEqual(answer["targets"], 16384)
        self.assertEqual(answer["observed_novelty"]["mean"], .25)
        self.assertEqual([r["state_bytes"] for r in answer["levels"]], [0, 0, 56, 56, 112]*2)
        for row in answer["effects"]:
            self.assertAlmostEqual((row["corrected"] - row["regressed"]) * 100. / 16384,
                                   row["points"]["mean"], places=11)
            self.assertEqual(row["history"]["early_only"]["count"], 0)
            self.assertIsNone(row["history"]["suffix"]["inside"])
        for row in answer["levels"]:
            self.assertAlmostEqual(row["loss"]["mean"], row["conditional"]["mean"] +
                                   row["between"]["mean"], places=11)
            if row["upper_bound"] is not None:
                self.assertLessEqual(row["max_prefix_excess"], row["upper_bound"] + 1.e-10)
        with self.assertRaises(ValueError):
            summarize(data, history[:, :-1])

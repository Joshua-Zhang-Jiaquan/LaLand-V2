import unittest

import numpy as np

from refinement_trial import VIEWS, READERS, summarize, render


def inputs():
    return {(m, w): {k: np.full((64, 256), 3., np.float64)
                     for k in (READERS if w == 4 else (*READERS, "lookup4"))}
            for m, w in VIEWS}


def score(data):
    return summarize(data, {k: {j: (x < 2.) for j, x in v.items()} for k, v in data.items()})


class Interaction(unittest.TestCase):
    def test_identity_has_no_effect(self):
        report = score(inputs())
        self.assertTrue(all(e["descriptive"] and e["mean"] == 0.
                            and e["simultaneous"] == [0., 0.] for e in report["effects"]))
        self.assertFalse(any(report["checks"].values()))
        self.assertIn("missed", render(report))

    def test_sign_and_conditional_difference(self):
        views = inputs()
        gain = (1. + np.arange(64)[:, None] / 100.) / 100
        views["intact", 16]["native"] -= gain
        views["intact", 16]["contextual"] -= 3 * gain
        views["single", 4]["native"] -= 2 * gain
        report = score(views)
        self.assertEqual(len(report["effects"]), 12)
        for j, factor in [(0, -2), (5, 2), (6, 1), (8, 3), (10, -1), (11, 2)]:
            self.assertAlmostEqual(report["effects"][j]["mean"], factor * gain.mean())
        self.assertTrue(all(report["checks"].values()))
        views["intact", 16]["contextual"] += 2 * gain
        self.assertFalse(score(views)["checks"]["synergy"])

    def test_incomplete_or_exchanged_shape_fails(self):
        bad = inputs()
        del bad["single", 16]["lookup4"]
        with self.assertRaises(ValueError):
            score(bad)
        bad = inputs()
        bad["intact", 16]["contextual"] = bad["intact", 16]["contextual"].T
        with self.assertRaises(ValueError):
            score(bad)

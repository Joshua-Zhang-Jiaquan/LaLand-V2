"""Tiny greedy decoding, scope separation and ordered component verification."""

from pathlib import Path
import unittest

import numpy as np

from confirmation_training.binding import bind
from guard_greedy.tests.test_tiny import tiny
from mass_floor import run
from mass_floor.dense import compare


class Integration(unittest.TestCase):
    def test_tiny_greedy(self):
        rows = bind(tiny, compare=compare)()
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertEqual(
                (r["lookups"], r["emissions"], r["generated"]), (12, 12, 10)
            )
            self.assertGreater(r["admitted"], 0)
            self.assertTrue(r["replay_equal"])
            self.assertEqual(r["greedy_mismatches"], 0)

    def test_sources(self):
        self.assertEqual(
            run.sources()["mass_floor/run.py"], run.file_hash(Path(run.__file__))
        )
        parent = run.read(run.HERE.parent / "interval_copy/comparison.json", run.PARENT)
        self.assertEqual(parent["primary"], 11394)
        self.assertEqual(parent["earlier"], 10882)
        self.assertFalse(parent["eligible_for_selection"])

    def test_intervention_preserves_targets(self):
        x = np.arange(131072, dtype=np.uint32)
        x[-250:-244] = x[8:14]
        y = x[::-1].copy()
        views, witness = run.historical_panel(x, y)
        self.assertEqual(len(witness), 32)
        self.assertTrue(np.array_equal(views[0][0][65280:], views[1][0][65280:]))
        self.assertTrue(np.array_equal(views[1][0][:65280], y[:65280]))
        self.assertNotEqual(witness, run.historical_panel(y, x)[1])

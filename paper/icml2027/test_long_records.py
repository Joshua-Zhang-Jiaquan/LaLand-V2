"""Reject changes in either endpoint, the training budget or the paired source control."""

from copy import deepcopy
from unittest import TestCase

import long_records as r


class WideTraining(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = r.load()

    def test_archived_insert(self):
        text = r.render(self.data)
        self.assertEqual(text, r.TEX.read_text())
        self.assertEqual(text.count(r"\begin{table}"), 2)
        self.assertIn("7,852,516,352 positions", text)

    def test_crossed_experiments(self):
        entries = (
            (r.W0, "step"),
            (r.W, "results", "injected", "arms", "H2", "all", "unrelated"),
            (r.D, "results", "revision", "exact_controls", "H2", "unrelated", "english", "end"),
            (r.W, "readers", "F2", "checkpoint"),
            (r.Q, "readers", "H1", "header", "boundary"),
            (r.Q, "readers", "H2", "gap", "base", "mean"),
            (r.D, "results", "revision", "latest", "readers", "F2", "end", "mean"),
            (r.M, "metrics", "relative", "observations", 1, "band95", 0),
            (r.M, "metrics", "context", "observations", 5, "ci95", 1),
            (r.T, "results", "F", "credited_hours", "budget"),
            (r.T, "results", "H", "trainer_hours", "effects", "same", "long", "mean"),
            (r.T, "costs", "11394", "H1", "credited_hours"),
            (r.A, "current", "observations", 1, "sha256"),
            (r.S, "binding", "not_before"),
            (r.S, "results", "zero_control", "exact"),
            (r.CHANGE, "ordered_agree"),
            (r.CHANGE, "reports", 0),
            (r.CHANGE, "results", "effects", "all", "live_length", "mean"),
        )
        for path in entries:
            with self.subTest(path=path):
                data = deepcopy(self.data)
                dest = data
                for name in path[:-1]:
                    dest = dest[name]
                key = path[-1]
                value = dest[key]
                dest[key] = (
                    not value
                    if type(value) is bool
                    else "a" * 64 if isinstance(value, str) else value + 1
                )
                with self.assertRaises(ValueError):
                    r.render(data)

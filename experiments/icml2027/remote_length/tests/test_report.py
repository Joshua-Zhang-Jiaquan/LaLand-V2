"""Consistency checks on public data. No model or private history files."""
from copy import deepcopy
import unittest

from remote_length.report import HERE, read, render, verify


class SparseReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pin = "480779cba07bfcf9568206855077a24ead999e1c0180ebe42eefb02f90092cd5"
        cls.original = read(HERE / "trained-11778.json", cls.pin)

    def test_matches_public_summary(self):
        self.assertEqual(render(self.original) + "\n", (HERE / "TABLES.md").read_text())
        with self.assertRaises(ValueError):
            read(HERE / "trained-11778.json", "1" * 64)

    def test_rejects_contradictory_decision_or_wrong_population(self):
        for change in ("useful", "adaptive"):
            doc = deepcopy(self.original)
            doc["metrics"]["criteria"][change] = True
            with self.assertRaises(ValueError):
                verify(doc)
        for key, wrong in (("population", "continuous"), ("step", 11650), ("arm", "H2"),
                           ("receipt", "a" * 64), ("evidence", "0" * 64)):
            with self.assertRaises(ValueError):
                verify(dict(self.original, **{key: wrong}))

    def test_miscount_and_risk(self):
        r = deepcopy(self.original)
        r["observations"]["first"]["active"] += 1
        with self.assertRaises(ValueError):
            verify(r)
        r = deepcopy(self.original)
        m = r["metrics"]["recipient_risk"]["neural262"]["all"]
        m["max_positive_increase"] = m["max_increase"] = 0.003
        with self.assertRaises(ValueError):
            verify(r)

    def test_changed_arithmetic(self):
        for k in ("all", "later"):
            r = deepcopy(self.original)
            r["metrics"]["scores"]["neural524"][k]["swap"]["mean"] += 0.1
            with self.assertRaises(ValueError):
                verify(r)

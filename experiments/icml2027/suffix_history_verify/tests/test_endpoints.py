"""Verify published endpoint commitments without touching private records."""

import unittest
from pathlib import Path

from suffix_history_verify.__main__ import REPORTS, header

HERE = Path(__file__).resolve().parents[2] / "suffix_history"


class FrozenHistory(unittest.TestCase):
    def test_both_ordered_endpoints(self):
        self.assertEqual(tuple(REPORTS), (8954, 10882))
        for step in REPORTS:
            path = HERE / f"f2-f1-{step}.json"
            r = header(path, step)
            self.assertEqual(r["binding"]["step"], step)
            self.assertFalse(r["binding"]["eligible_for_selection"])
            self.assertEqual(r["binding"]["pairs"], 55)
            with self.assertRaises(ValueError):
                header(path, 8954 if step == 10882 else 10882)

    def test_reject_undesignated(self):
        for k in (True, 8954.0, 8955, 11002):
            with self.assertRaises(ValueError):
                header(HERE / "f2-f1-8954.json", k)

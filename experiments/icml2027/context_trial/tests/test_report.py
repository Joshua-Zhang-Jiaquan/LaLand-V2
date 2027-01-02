"""Aggregate checks without any token-level files."""
from hashlib import sha256
import json
from pathlib import Path
import unittest

from context_trial.report import PIN, check, render

ROOT = Path(__file__).resolve().parents[1]


class TestReport(unittest.TestCase):
    def setUp(self):
        raw = (ROOT / "result.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), PIN)
        self.x = json.loads(raw)

    def test_replay(self):
        self.assertEqual(render(self.x), (ROOT / "TABLES.md").read_text())
        r = check(self.x)
        self.assertEqual(r["comparison"]["calibrated"]["wins"], 64)
        self.assertFalse(r["comparison"]["context_alternative"]["passes"])
        self.assertEqual(r["change"]["contextual"]["correct"], 8252)

    def test_domain_swap(self):
        s = self.x["domains"]["calibrated"]
        s["english"], s["chinese"] = s["chinese"], s["english"]
        with self.assertRaises(ValueError):
            check(self.x)

    def test_wrong_holm_family(self):
        r = self.x["results"]["comparison"]["calibrated"]
        r["holm"] = r["p"] * 6
        with self.assertRaises(ValueError):
            check(self.x)

    def test_missing_regression(self):
        self.x["results"]["domain_changes"]["chinese"]["calibrated"]["lost"] -= 1
        with self.assertRaises(ValueError):
            check(self.x)

    def test_timing_units(self):
        self.x["offline"]["calibrated_cpu"]["median_seconds"] *= 1000
        with self.assertRaises(ValueError):
            check(self.x)


if __name__ == "__main__":
    unittest.main()

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest

from diagnostic_summary.identity import project, table
from sustained_protocol.tests.test_report import fake


class Identity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, fixtures = fake()
        cls.raw = json.dumps(fixtures).encode()
        cls.projection, cls.summary = project(cls.raw, sha256(cls.raw).hexdigest())

    def test_exact(self):
        self.assertIn("8/8", table(self.projection, self.summary))
        self.assertNotIn("local", self.projection["matches"]["cr_vs_c2"])
        with self.assertRaises(ValueError):
            project(self.raw + b" ", sha256(self.raw).hexdigest())

    def test_inconsistent(self):
        for field, value in (("weights", False), ("equal_ranks", 9), ("moments", 1),
                             ("clipped", False), ("equal_ranks", 7), ("extra", True)):
            item = deepcopy(self.projection)
            item["matches"]["cr_vs_c2"][field] = value
            with self.assertRaises(ValueError):
                table(item, self.summary)

    def test_mismatched_snapshot(self):
        summary = deepcopy(self.summary)
        summary["max_worker_seconds"] += 1.0
        with self.assertRaises(ValueError):
            table(self.projection, summary)

    def test_completed_failure(self):
        root = Path(__file__).resolve().parents[1]
        fixture = json.loads((root / "identity.json").read_bytes())
        failed = json.loads((root / "arithmetic.json").read_bytes())["summary"]
        result = table(fixture, failed)
        self.assertEqual(result.count("0/8"), 5)
        self.assertEqual(result.count("different |"), 20)
        self.assertFalse(failed["passed"])
        self.assertTrue(failed["comparisons"]["cr_vs_c2"]["passed"])

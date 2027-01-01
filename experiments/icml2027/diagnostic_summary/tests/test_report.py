from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from diagnostic_summary import load, validate_arithmetic, validate_timing
from diagnostic_summary.table import report
from generated_device.verify_result import validate as numerical
from sustained_protocol import validate as profile
from sustained_protocol.tests.test_report import fake


class Summary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw, ref = fake()
        cls.arithmetic = numerical(ref)
        cls.timing = dict(profile(raw, ref), launcher_seconds=2111.0)

    def test_read_pins(self):
        d = dict(summary=self.arithmetic, receipt="b" * 64)
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "obs"
            f.write_text(json.dumps(d, sort_keys=True))
            pin = sha256(f.read_bytes()).hexdigest()
            self.assertEqual(load(f, pin), self.arithmetic)
            f.write_text(json.dumps(d, sort_keys=True) + "\n")
            with self.assertRaises(ValueError):
                load(f, pin)

    def test_approved_and_failed_cases(self):
        a = deepcopy(self.arithmetic)
        a["approved"] = True
        with self.assertRaises(ValueError):
            validate_arithmetic(a)
        b = deepcopy(self.arithmetic)
        b["updates"]["nr"]["data"] = "2" * 64
        with self.assertRaises(ValueError):
            validate_arithmetic(b)
        c = deepcopy(self.arithmetic)
        c["memory"]["max_reserved_fraction"] = 0.99
        with self.assertRaises(ValueError):
            validate_arithmetic(c)
        d = deepcopy(self.arithmetic)
        d["comparisons"]["c1_vs_n1"]["passed"] = False
        with self.assertRaises(ValueError):
            validate_arithmetic(d)

    def test_no_rate_without_a_match(self):
        self.assertIn("No verified sustained rate", report(self.arithmetic))
        t = deepcopy(self.timing)
        t["first_two"][1]["metrics"] = False
        with self.assertRaises(ValueError):
            validate_timing(t)
        t.update(matches_arithmetic=False, usable_for_feasibility=False)
        lines = report(self.arithmetic, t)
        self.assertIn("Timing unusable", lines)
        self.assertNotIn("Positions/s", lines)

    def test_timing(self):
        table = report(self.arithmetic, self.timing)
        self.assertIn("209,715", table)
        self.assertIn("full interval is above", table)
        self.assertIn("131,558", table)
        self.assertIn("zero optimizer hours", table)
        self.assertIn("Teacher targets", table)

    def test_window_and_sensitivity(self):
        for field in ("seconds", "h100_hours", "positions_per_second", "first_40_positions_per_second"):
            t = deepcopy(self.timing)
            t["rates"]["synchronized"][field] += 0.5
            with self.assertRaises(ValueError):
                validate_timing(t)
        t = deepcopy(self.timing)
        t["warmup_sections"]["sensitivity"]["scenarios"]["targets"]["half"]["seconds"] += 1.
        with self.assertRaises(ValueError):
            validate_timing(t)
        t = deepcopy(self.timing)
        t["rates"]["wall"]["ci95"][0] -= 100.
        with self.assertRaises(ValueError):
            validate_timing(t)

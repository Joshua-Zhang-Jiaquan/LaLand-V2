"""Synthetic checks plus a full rebuild from the public records."""

from pathlib import Path
import hashlib
import importlib.util
import json
import unittest
from unittest.mock import patch

source = Path(__file__).resolve().parents[1] / "render.py"
spec = importlib.util.spec_from_file_location("cycle_four_render", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Digest(unittest.TestCase):
    def test_all_committed_inputs_and_text(self):
        manifest = module.HERE / "sources.json"
        data = json.loads(manifest.read_bytes())
        report, receipt = module.generate(data["step"])
        self.assertEqual((module.HERE / "EVIDENCE.md").read_text(), report)
        self.assertEqual(manifest.read_text(), receipt)
        for rel, expected in data["inputs"].items():
            actual = hashlib.sha256((module.BASE / rel).read_bytes()).hexdigest()
            self.assertEqual(actual, expected)
        self.assertRegex(report, r"F2 minus that on F1")
        self.assertNotIn("nan [", report.lower())

    def test_bad_cuts_or_weights(self):
        for v in [8834, 8954, 9089, 10882, 11394]:
            with self.assertRaises(ValueError):
                module.generate(v)
        for x in ([0.12, 0.11], [0.12, float("nan")]):
            with self.assertRaises(ValueError):
                module.interval(dict(mean=0.1, ci95=x))

    def test_fail_if_reference_gap_or_cpu_agreement_changes(self):
        original = module.Evidence.load
        for name in ("shared_text/paired-8834", "donor_65/evidence/f2-8954"):

            def load(self, key):
                data = original(self, key)
                if key == name:
                    if name.startswith("shared"):
                        data["models"]["F2"]["bpb"] += 0.1
                    else:
                        data["results"]["eligible_interpretation"] = False
                return data

            with patch.object(module.Evidence, "load", load):
                with self.assertRaises(ValueError):
                    module.generate(9088)

    def test_separate_admission_credit_and_late_reference(self):
        text, _ = module.generate(9728)
        for part in (
            "132.2453 of 500",
            "98.5611 additional",
            "12.7616",
            "230.81 H100-hours",
            "245.00 H100-hours",
            "1.35583",
            "0.79135",
        ):
            self.assertIn(part, text)
        self.assertNotIn("Credited H100-h", text)
        prior, _ = module.generate(9600)
        self.assertNotIn("1.35583", prior)
        self.assertNotIn("At [recovery admission]", prior)

    def test_interruption_and_late_result_substitution(self):
        original = module.Evidence.load
        for target, keys in (
            ("restart_audit/stopped", ["totals", "retained_optimizer_h"]),
            ("efficiency_v4/through-8954", ["measured", "H1", "credited_hours"]),
            ("restart_audit/reservation", ["stop"]),
            (
                "shared_interruption/paired-9728",
                ["paired_change", "F2_gap_change", "mean"],
            ),
            (
                "stable_transfer/evidence/development-8834",
                ["results", "effects", "4K", "all", "C_minus_D", "mean"],
            ),
        ):

            def load(self, key):
                obj = original(self, key)
                if key == target:
                    parent = obj
                    for item in keys[:-1]:
                        parent = parent[item]
                    parent[keys[-1]] += 0.001
                return obj

            with (
                self.subTest(target=target),
                patch.object(module.Evidence, "load", load),
            ):
                with self.assertRaises(ValueError):
                    module.generate(9728)


if __name__ == "__main__":
    unittest.main()

"""Validate published contrasts independently of the CPU runner or model package."""

from copy import deepcopy
from pathlib import Path
from unittest import TestCase

from cycle_four_findings.mechanism import read, render, reconcile


class FrozenTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = read()

    def test_reproduce(self):
        expected = Path(__file__).resolve().parents[1] / "MECHANISM.md"
        self.assertEqual(expected.read_text(), render(self.records))

    def test_conservation(self):
        for arm, v in self.records.items():
            r = reconcile(v, arm)

            def nats(k):
                row = r[k]
                return row["control"]["estimate"] - row["candidate"]["estimate"]

            total = nats("Both corrections")
            self.assertAlmostEqual(
                total,
                nats("State at original bias") + nats("Bias at corrected state"),
                13,
            )
            self.assertAlmostEqual(
                total,
                nats("Bias at original state") + nats("State at corrected bias"),
                13,
            )

    def test_reject_inconsistent(self):
        for key, value in [
            (("promotion",), True),
            (("step",), 8835),
            (("split",), "training"),
            (("retrieval", "english", "exact", "bias_only"), 21),
            (("retrieval", "chinese", "live_gpu_disagreements"), 1),
            (("bias_gain_at_first_state", "documents"), 235),
            (("state_gain_without_pointer", "estimate"), float("nan")),
            (("state_gain_at_first_bias", "ci95"), [0.3, 0.5]),
            (("live_gain", "short", "control", "estimate"), 4.9),
            (("live_gain", "neither_no_pointer", "draws"), 9999),
        ]:
            with self.subTest(field=key):
                rec = deepcopy(self.records)
                data = rec["H2"]
                for part in key[:-1]:
                    data = data[part]
                data[key[-1]] = value
                with self.assertRaises(ValueError):
                    render(rec)

    def test_bias_must_vanish_without_pointer(self):
        rec = deepcopy(self.records)
        cells = rec["F2"]["live_gain"]
        cells["bias_only_no_pointer"] = cells["state_only_no_pointer"]
        with self.assertRaises(ValueError):
            render(rec)

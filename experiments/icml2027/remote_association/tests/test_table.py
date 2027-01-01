import json
from unittest import TestCase

from remote_association.table import HERE, report, verify


class PublicReport(TestCase):
    def test_release(self):
        self.assertEqual(report() + "\n", (HERE / "TABLES.md").read_text())
        self.assertIn("Did not pass.", report())

    def test_swapped_signs_and_bad_intervals(self):
        data = (HERE / "result.json").read_bytes()
        for change in ("slot", "sign", "decision", "interval", "language"):
            with self.subTest(change=change):
                r = json.loads(data)["results"]
                if change == "slot":
                    r["slots"]["first"]["effects"]["interaction"]["mean"] += 0.001
                elif change == "sign":
                    r["effects"]["intact_gain"]["mean"] *= -1
                elif change == "decision":
                    r["both_positive"] = True
                elif change == "interval":
                    r["effects"]["interaction"]["simultaneous95"][0] += 0.0001
                else:
                    r["levels"]["native_intact"]["by_domain"]["en"] = 0
                with self.assertRaises(ValueError):
                    verify(r)

"""Cross-check the clock estimates without access to private development rows."""

import copy
import unittest

from wide_clock.table import PINS, HERE, check_point, read, render, verified


class TestCostEvidence(unittest.TestCase):
    def test_rebuild(self):
        self.assertEqual("\n".join(render()) + "\n", (HERE / "TABLES.md").read_text())
        for step in PINS:
            self.assertTrue(verified(step)["results"]["F"]["credited_hours"]["bracketed"])

    def test_clock_and_domain_corruption(self):
        p = verified(11136)
        obs = {
            int(n): read(HERE.parent / "wide_language" / "evidence" / f"all-{n}.json", pin)
            ["results"]["effects"] for n, pin in p["inputs"].items()
        }
        for field in ("later_weight", "later", "positive_both_observed", "domain", "sign"):
            bad = copy.deepcopy(p)
            r = bad["results"]["F"]["credited_hours"]
            if field == "domain":
                r["effects"]["interpolated"]["first_long"]["by_domain"]["qa"] += 1e-5
            elif field == "sign":
                r["effects"]["after"]["context"]["mean"] *= -1
            else:
                r[field] += 1
            with self.assertRaises(ValueError):
                check_point(bad, "F", "credited_hours", obs)

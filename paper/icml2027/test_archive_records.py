"""Exercise the archive appendix with public inputs and in-memory mutations."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import archive_records as a
from verify import inventory


class ArchiveRecords(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = a.load()

    def reject(self, path, value):
        data = deepcopy(self.data)
        place = data
        for key in path[:-1]:
            place = place[key]
        place[path[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            a.render(data)

    def test_rebuild(self):
        text = a.render(self.data)
        self.assertEqual(text, a.render(a.load()))
        self.assertEqual(inventory(text), (1, 5))
        self.assertNotRegex(text, r"@[A-Z_]+@|github\.com|LaLand|Relay|524K|;|\x1b")
        for label in (r"\label{app:archive}", r"\label{tab:archive}", "all 20 contrasts",
                      "20,000", "64 reused", r"\(1/2\)", "12,288", "16,384",
                      r"RL \(-\) ClusterAll & 2.778280 & 2.689018 & \(+0.089263\)",
                      r"[+0.070367,+0.108159]\) & \(+62\)",
                      r"ClusterAll \(-\) RA & 2.689018 & 2.637665 & \(+0.051352\)",
                      r"[+0.027815,+0.074889]\) & \(+98\)",
                      r"Q \(-\) D & 2.639160 & 2.639216 & \(-0.000057\)",
                      r"[-0.000145,+0.000031]\) & \(-2\)",
                      r"Q \(-\) Cluster & 2.639160 & 2.688747 & \(-0.049587\)",
                      r"[-0.072752,-0.026422]\) & \(-87\)",
                      r"Cluster \(-\) ClusterAll & 2.688747 & 2.689018 & \(-0.000271\)",
                      r"[-0.000671,+0.000130]\) & \(-3\)", "below 0.020", "0.002-nat",
                      "0.140615", r"63.48\%", "946", "+0.098986", "-0.009723", "495 KiB",
                      "15 MiB", "5,815,296", "21,037,056", r"27.34\%"):
            self.assertIn(label, text)
        a.verify()
        with patch.object(a, "TEX") as artifact:
            artifact.read_bytes.return_value = text.replace("63.48", "63.49").encode()
            with self.assertRaises(ValueError):
                a.verify()

    def test_pins_and_alignment(self):
        self.assertEqual(len(a.SOURCES), 6)
        for key in a.SOURCES:
            with self.subTest(key=key), patch.dict(a.SOURCES, {key: "0" * 64}):
                with self.assertRaises(ValueError):
                    a.load()
        self.reject((a.PLAN,), self.data[a.PLAN].replace("0.02", "0.20"))
        self.reject((a.RESULT, "protocols", a.PLAN), "0" * 64)
        self.reject((a.PRIOR, "protocols", a.MISSING), "0" * 64)
        self.reject((a.RESULT, "checkpoint"), "other")
        self.reject((a.PRIOR, "linked_targets"), "reordered")
        self.reject((a.PRIOR, "panel_digest"), "another panel")
        self.reject((a.RESULT, "controls", "archive_invariant"), False)
        self.reject((a.RESULT, "controls", "prefix_forecast"), 2.1e-5)
        self.reject((a.RESULT, "controls", "pivots", 2), 17)
        self.reject((a.PRIOR, "outcomes", "mid"), self.data[a.PRIOR]["outcomes"]["zero"])

    def test_decisions_and_signed_family(self):
        c = (a.RESULT, "comparison")
        self.reject(c + ("draws",), 10000)
        self.reject(c + ("effects",), self.data[a.RESULT]["comparison"]["effects"][:-1])
        self.reject(c + ("effects", 15, "left"), "RA")
        self.reject(c + ("effects", 16, "mean"), -.051352)
        self.reject(c + ("effects", 12, "domains", "math"), .01)
        self.reject(c + ("effects", 19, "descriptive"), True)
        self.reject(c + ("effects", 6, "simultaneous", 1), .000031)
        self.reject(c + ("effects", 3, "sd"), float("nan"))
        self.reject(c + ("checks", "retains"), True)
        self.reject(c + ("checks", "scalar_cost"), False)
        self.reject((a.RESULT, "independent", "critical"), 1.96)

    def test_occurrence_contributions(self):
        row = (a.RESULT, "comparison", "effects", 15)
        self.reject(row + ("groups", "far", "targets"), 947)
        self.reject(row + ("groups", "far", "gain"), .098986)
        self.reject(row + ("groups", "far", "fixed"), 65)
        self.reject(row + ("by_domain", "QA", "groups", "inside", "contribution"), 0.)
        self.reject(row + ("by_domain", "English", "wins"), 18)
        prior = self.data[a.PRIOR]["outcomes"]["mid"]["effects"]
        idx = next(i for i, e in enumerate(prior) if (e["left"], e["right"]) == ("RL", "RA"))
        self.reject((a.PRIOR, "outcomes", "mid", "effects", idx, "groups", "far",
                     "contribution"), .098986)

    def test_storage_and_products(self):
        self.reject((a.RESULT, "archive_bytes", "cluster"), 491520)
        for cell in ("506,880", "15,728,640", "5,815,296", "21,037,056", "1,473,740,800",
                     "5,389,680,640", "4,227,072"):
            self.reject((a.BUDGET,), self.data[a.BUDGET].replace(cell, "0"))

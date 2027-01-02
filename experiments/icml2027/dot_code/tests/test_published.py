"""Verify the aggregate and the frozen training record without any private inputs."""

import hashlib
import json
from pathlib import Path
import unittest

from dot_code import budget, report


HERE = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Published(unittest.TestCase):
    def setUp(self):
        self.d = json.loads((HERE / "result.json").read_bytes())
        self.c = self.d["comparison"]

    def test_binding(self):
        d = self.d
        training = HERE / "training.json"
        fit = json.loads(training.read_bytes())
        self.assertEqual(digest(training), d["frozen"])
        self.assertEqual(digest(HERE / "result.json"), "d2fca7d4961b1f70b556db2165d38910b109b502d9b1d16e3181a0acad3820b5")
        self.assertEqual(fit["commit"], "099746fd9b15ad63305cdca257a2ae4abf580060c7a3a4a858ec2ea30a20476a")
        self.assertEqual(fit["model"], d["checkpoint"])
        self.assertEqual(fit["binding"], d["protocols"])
        self.assertEqual((fit["documents"], fit["positions"]), (192, 24576))
        self.assertEqual(fit["checks"], d["training"])
        for module in ("report.py", "codec.py", "budget.py", "DESIGN.md"):
            self.assertEqual(digest(HERE / module), fit["binding"]["dot_code/" + module])

    def test_edits_and_budget(self):
        d = self.d
        self.assertEqual((d["measured"], d["replayed"]), (64, 71))
        self.assertEqual((self.c["documents"], self.c["targets"]), (64, 16384))
        check = d["controls"]
        self.assertEqual(check["pivots"], [0, 15, 16, 31, 32, 123, 255])
        self.assertEqual(check["checks"], 49)
        self.assertTrue(check["archive_invariant"])
        self.assertLessEqual(check["prefix_forecast"], 2e-5)
        self.assertLessEqual(check["expanded_dot_error"], 2e-6)
        self.assertEqual(d["archive_bytes"]["C2"], 41 * 12288)
        for mode, nbytes in d["archive_bytes"].items():
            self.assertEqual(nbytes, budget.count(mode)["archive"])

    def test_differences(self):
        c = self.c
        self.assertEqual(len(c["losses"]), 13)
        self.assertEqual(self.d["independent"]["effects"], 13)
        self.assertLess(self.d["independent"]["maximum"], 1e-12)
        self.assertEqual(report.render(c), (HERE / "TABLES.md").read_text())
        values = {row["path"]: row for row in c["losses"]}
        self.assertEqual(len(c["effects"]), 13)
        for row in c["effects"]:
            left = values[row["left"]]
            right = values[row["right"]]
            self.assertAlmostEqual(left["mean"] - right["mean"], row["mean"], places=12)
            self.assertEqual(right["correct"] - left["correct"], row["fixed"] - row["broken"])
        self.assertEqual({k for k, v in c["checks"].items() if v}, {"improves", "alignment"})
        self.assertGreater(c["effects"][1]["simultaneous"][0], .020)
        self.assertGreater(c["effects"][2]["simultaneous"][0], .020)
        self.assertAlmostEqual(
            c["effects"][2]["mean"],
            c["effects"][6]["mean"] + c["effects"][7]["mean"], places=12,
        )

"""Check the anonymous controls, fit, budget and decision from the two frozen releases."""

import hashlib
import json
from pathlib import Path
import unittest

from rate_archive import budget, report

HERE = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Published(unittest.TestCase):
    def setUp(self):
        self.d = json.loads((HERE / "result.json").read_bytes())
        self.c = self.d["comparison"]
        self.root = HERE.parent / "dot_code"
        self.old = json.loads((self.root / "result.json").read_bytes())

    def test_binding(self):
        d = self.d
        training = HERE / "training.json"
        fit = json.loads(training.read_bytes())
        self.assertEqual(digest(training), d["frozen"])
        self.assertEqual(digest(HERE / "result.json"), "a808311e877247f07bddf1daf81b05b328109ac3b4bdf8a0f20627e333666790")
        self.assertEqual(fit["commit"], "a5f9764aaef3bbc0b552b5e87dd6d7321c50a8193ec9a8359412af0665c98687")
        self.assertEqual(fit["model"], d["checkpoint"])
        self.assertEqual(fit["binding"], d["protocols"])
        self.assertEqual((fit["documents"], fit["positions"]), (192, 24576))
        self.assertEqual(fit["checks"], d["training"])
        self.assertEqual(fit["threads"], 1)
        for module in ("__init__.py", "report.py", "codec.py", "budget.py", "DESIGN.md", "BUDGET.md"):
            self.assertEqual(digest(HERE / module), fit["binding"]["rate_archive/" + module])
        previous = json.loads((self.root / "training.json").read_bytes())
        for k in ("prompts", "sample", "model"):
            self.assertEqual(previous[k], fit[k])

    def test_unchanged(self):
        old, d = self.old, self.d
        self.assertEqual(old["binding"], d["previous"])
        for k in ("model", "mode", "measured", "replayed", "checkpoint", "seed", "step",
                  "positions", "panel_digest", "linked_targets", "reference"):
            self.assertEqual(d[k], old[k])
        levels = {r["path"]: r for r in old["comparison"]["losses"]}
        for row in self.c["losses"][:5]:
            self.assertEqual(row, levels[row["path"]])

    def test_edits_and_budget(self):
        d = self.d
        self.assertEqual((d["measured"], d["replayed"]), (64, 71))
        self.assertEqual((self.c["documents"], self.c["targets"]), (64, 16384))
        check = d["controls"]
        self.assertEqual(check["pivots"], [0, 15, 16, 31, 32, 123, 255])
        self.assertEqual(check["checks"], 49)
        self.assertEqual(check["dense_oracles"], 7)
        self.assertTrue(check["archive_invariant"])
        self.assertLessEqual(check["prefix_forecast"], 2e-5)
        self.assertLessEqual(check["prefix_loss"], 2e-5)
        self.assertLessEqual(check["expanded_dot_error"], 2e-6)
        self.assertEqual(d["archive_bytes"]["M"], 161*12288)
        self.assertEqual(set(d["archive_bytes"]), set(report.PATHS[5:]))
        for mode, nbytes in d["archive_bytes"].items():
            self.assertEqual(nbytes, budget.count(mode)["archive"])
            self.assertEqual(check["directions"][mode], budget.count(mode)["axes"])

    def test_differences(self):
        c = self.c
        self.assertEqual(len(c["losses"]), 12)
        self.assertEqual(self.d["independent"]["effects"], 14)
        self.assertLess(self.d["independent"]["maximum"], 1e-12)
        self.assertEqual(report.render(c), (HERE / "TABLES.md").read_text())
        values = {row["path"]: row for row in c["losses"]}
        self.assertEqual(len(c["effects"]), 14)
        for row in c["effects"]:
            left = values[row["left"]]
            right = values[row["right"]]
            self.assertAlmostEqual(left["mean"] - right["mean"], row["mean"], places=12)
            self.assertEqual(right["correct"]-left["correct"], row["fixed"]-row["broken"])
        a = c["effects"]
        self.assertAlmostEqual(a[2]["mean"], a[5]["mean"]+a[6]["mean"], places=12)
        self.assertAlmostEqual(a[12]["mean"], a[10]["mean"]+a[2]["mean"], places=12)
        self.assertAlmostEqual(a[13]["mean"], a[8]["mean"]-a[9]["mean"], places=12)

    def test_decision(self):
        e = self.c["effects"]
        passes = []
        for j, threshold in enumerate((.010, .020, .020, .010, .005)):
            low, high = e[j]["simultaneous"]
            passed = high < threshold if j in (1, 2) else low > 0 and e[j]["mean"] >= threshold
            passes.append(passed and not e[j]["descriptive"])
        names = ("improves", "retains", "address", "recovery", "alignment")
        self.assertEqual(self.c["checks"], dict(zip(names, passes, strict=True)))
        self.assertEqual(tuple(passes), (True, True, True, True, True))
        allocation = all(e[j]["simultaneous"][0] > 0 and not e[j]["descriptive"] for j in (7, 8, 9))
        self.assertIs(allocation, True)

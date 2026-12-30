"""Check the continuation forecast against the independent byte accounting."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from transfer_storage import continuation as c


class RemainingTest(unittest.TestCase):
    def setUp(self):
        self.runs = json.loads((c.ROOT / "paired.json").read_bytes())["runs"]
        self.readings = [
            json.loads((c.balance.HERE / f"preflight-34-{tag}.json").read_bytes()) for tag in "ab"
        ]

    def test_existing_cohort(self):
        snapshot = c.snapshot()
        self.assertEqual(snapshot["completed_screens"], 34)
        self.assertEqual(snapshot["pending_screens"], [20, 36, 37, 38])
        self.assertFalse(snapshot["approved"] or snapshot["capacity_reserved"])
        self.assertFalse(snapshot["remote_visibility_verified"])
        self.assertEqual(snapshot["pairs"], 207)
        self.assertEqual(snapshot["free_bytes"]["private"], 648758165504)
        expected = [(17, 502091929772, 184927300892), (35, 473314221580, 98483296540)]
        for row, (pending, before, after) in zip(
            snapshot["scenarios"].values(), expected, strict=True
        ):
            self.assertEqual(row["pending_screen_bytes"] // (1 << 30), pending)
            self.assertEqual(row["private_margin_after_finalists"], before)
            self.assertEqual(row["private_margin"], after)
            self.assertGreater(row["current_volume_only_shortfall"], 0)
            self.assertGreater(row["candidate_margin"], 0)
            self.assertGreaterEqual(before - after, 6 * 22 * 2 * (1 << 30))

    def test_missing_and_changed(self):
        self.runs["18"]["step"] = 500
        with self.assertRaisesRegex(ValueError, "roster"):
            c.evidence(self.runs, c.ROOT)
        del self.runs["18"]
        with self.assertRaisesRegex(ValueError, "roster"):
            c.evidence(self.runs, c.ROOT)

    def test_bytes(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / (self.runs["07"]["arm"] + ".json")).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "unrecognized"):
                c.evidence(self.runs, folder)

    def test_ignore_later_reports(self):
        self.runs["20"] = {"step": 511}
        self.assertEqual(len(c.evidence(self.runs, c.ROOT)), 28)

    def test_wrong_finished_set(self):
        ids = c.evidence(self.runs, c.ROOT)
        for bad in (ids + [37], ids[1:], ids[:-1] + [20], ids[1:] + [ids[-1]]):
            with self.assertRaisesRegex(ValueError, "cutoff"):
                c.project(self.readings, bad)

    def test_no_credit_for_temporary_capacity(self):
        self.readings[0]["private"]["available_bytes"] = 0
        result = c.project(self.readings, c.evidence(self.runs, c.ROOT))
        for row in result["scenarios"].values():
            self.assertEqual(row["private_margin"], -row["private_with_transient"])
            self.assertEqual(
                row["current_volume_only_shortfall"], row["current_volume_only_tensor_bytes"]
            )
            self.assertLess(row["private_margin_after_finalists"], 0)

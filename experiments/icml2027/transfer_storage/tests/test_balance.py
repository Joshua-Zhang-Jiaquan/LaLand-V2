"""Recompute the public two-volume planning arithmetic without PyTorch."""

import unittest

from transfer_storage import balance as b


class CapacityTest(unittest.TestCase):
    def test_inventory(self):
        a = b.capacity(*b.load())
        self.assertEqual((a["pairs"], a["transfer_writes"], a["completed_screens"]), (207, 224, 23))
        self.assertFalse(
            any(a[k] for k in ("approved", "capacity_reserved", "remote_visibility_verified"))
        )
        for key, n in (("4-fixed", 22), ("4-illustrative", 26)):
            view = a["scenarios"][key]
            self.assertEqual(view["candidate_pair"], a["transfer_transient"] * n)
            self.assertEqual(view["candidate_with_transient"], a["transfer_transient"] * (n + 1))
            self.assertGreater(view["private_margin"], 0)
            self.assertGreater(view["candidate_margin"], 0)
            self.assertGreater(view["current_volume_only_shortfall"], 0)
        self.assertEqual(a["largest_scheduled_write_bytes"], a["transfer_transient"] * 112)

    def test_take_conservative_snapshot_and_report_shortages(self):
        x, y = b.load()
        x["private"]["available_bytes"] = 0
        y["candidate"]["available_bytes"] = 1
        a = b.capacity(x, y)
        self.assertEqual(a["free_bytes"], dict(private=0, candidate=1))
        for row in a["scenarios"].values():
            self.assertLess(row["private_margin"], 0)
            self.assertLess(row["candidate_margin"], 0)

    def test_reject_same_or_unordered_runs(self):
        x, y = b.load()
        for first, last in ((x, x), (y, x)):
            with self.assertRaises(ValueError):
                b.capacity(first, last)

    def test_reject_wrong_or_incomplete_probe(self):
        for alter in (
            lambda x: x.update(scope="remote"),
            lambda x: x.update(capacity_reserved=True),
            lambda x: x.update(same_device=True),
            lambda x: x.update(hardware_qualified=True),
            lambda x: x["checks"].pop("cleanup"),
            lambda x: x["checks"].update(file_fsync=False),
            lambda x: x["candidate"].update(available_bytes=-1),
            lambda x: x["private"].update(available_bytes=True),
            lambda x: x["candidate"].update(total_bytes=2**56),
        ):
            a, b2 = b.load()
            alter(a)
            with self.assertRaises(ValueError):
                b.capacity(a, b2)

"""Independent checks on observed capacity and temporary payload arithmetic."""

from unittest import TestCase
from unittest.mock import patch

from transfer_storage import december30 as update


class December(TestCase):
    def test_repeat(self):
        data = update.snapshot()
        current = data["planning"]
        self.assertEqual(data["times_utc"], ["2026-12-30T04:39:30Z", "2026-12-30T04:39:36Z"])
        self.assertEqual(current["free_bytes"], dict(private=760309874688, candidate=8201248440320))
        self.assertEqual(current["completed_screens"], 23)
        self.assertFalse(current["approved"] or current["capacity_reserved"])
        self.assertFalse(current["remote_visibility_verified"])
        for spec in current["scenarios"].values():
            self.assertEqual(
                spec["private_margin"]
                + spec["private_through_confirmation"]
                + current["primary_transient"],
                current["free_bytes"]["private"],
            )
            self.assertEqual(
                spec["candidate_margin"] + spec["candidate_pair"] + current["transfer_transient"],
                current["free_bytes"]["candidate"],
            )
            self.assertGreater(spec["current_volume_only_shortfall"], 0)
            self.assertGreater(spec["private_margin"], 0)
            self.assertGreater(spec["candidate_margin"], 0)

    def test_files_are_bound(self):
        with patch.object(update, "PINS", update.PINS[::-1]), self.assertRaises(ValueError):
            update.snapshot()

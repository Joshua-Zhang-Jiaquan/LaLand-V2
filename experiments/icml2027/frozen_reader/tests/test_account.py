"""Weight inventories and cast traffic from the frozen F2 parameter shapes."""

import unittest

from frozen_reader import account


class Inventory(unittest.TestCase):
    def test_storage_and_emission(self):
        for size, source, extra, table, recurring in (
            ("tiny", 235372, 131894, 96 * 16, 42627),
            ("200m", 802773132, 401567110, 248070 * 256, 198573475),
        ):
            with self.subTest(size=size):
                a = account(size, 256)
                self.assertEqual(a["source_storage_bytes"], source)
                self.assertEqual(a["additional_storage_bytes"], extra)
                self.assertEqual(a["combined_storage_bytes"], source + extra)
                self.assertEqual(a["setup_cast_output_bytes"], source - extra)
                self.assertEqual(sum(a["converted"].values()), (source - extra) // 2)
                self.assertEqual(a["native_recurring_cast_output_bytes"], 512 * recurring)
                self.assertEqual(a["native_text_slice_cast_output_bytes"], 512 * table)
                self.assertEqual(account(size, 0)["native_recurring_cast_output_bytes"], 0)
                self.assertEqual(account(size, 0)["additional_storage_bytes"], extra)

    def test_scope(self):
        for size, n in (("tiny", True), ("tiny", -1), ("200m", 2.5), ("1b", 2), (None, 1)):
            with self.assertRaises(ValueError):
                account(size, n)

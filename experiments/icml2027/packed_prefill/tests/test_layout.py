"""Pure integer checks. No tensor construction."""

import unittest

from packed_prefill.layout import estimate, layout


class TestGroups(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(layout(32), ((2,), (2,), 0))
        self.assertEqual(layout(4128), ((256, 2), (256, 2), 0))
        self.assertEqual(layout(8224), ((256, 256, 2), (512, 2), 512))
        self.assertEqual(layout(16384), ((256,) * 4, (1024,), 2048))
        self.assertEqual(layout(524288), ((256,) * 128, (32768,), 32768 * 7))
        prompt = layout(524288 - 256)
        self.assertEqual(prompt[1], (16384, 8192, 4096, 2048, 1024, 512, 256, 240))
        self.assertEqual(prompt[2], 32768 * 5 + 512)

    def test_packed_cost_includes_small_cases(self):
        one = estimate(32, 1, 2, 8, 4)
        self.assertEqual(one["native_archive_cat_bytes"], 0)
        self.assertEqual(one["packed_archive_copy_bytes"], 32 * 132)
        self.assertLess(one["net_copy_bytes_saved"], 0)
        mib = 1 << 20
        for heads, payload, state in ((2, 2064, 8320), (4, 4112, 16640)):
            row = estimate(524288, 8, heads, 64, 2)
            self.assertEqual(row["native_index_clone_bytes"], 127 * 48 * mib)
            self.assertEqual(row["packed_index_clone_bytes"], 0)
            self.assertEqual(row["native_archive_cat_bytes"], 7 * payload * mib)
            self.assertEqual(row["packed_archive_copy_bytes"], payload * mib)
            self.assertEqual(row["omitted_old_cat_bytes"], state * mib)
            self.assertEqual(row["net_copy_bytes_saved"], (6 * payload + 127 * 48 + state) * mib)
        for bad in (0, False, -32, 31, 524320):
            with self.assertRaises(ValueError):
                layout(bad)

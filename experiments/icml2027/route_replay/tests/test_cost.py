"""Structural payload checks. No assumptions about allocator reuse or throughput."""

import unittest

from route_replay import cost


class Payload(unittest.TestCase):
    def test_full_width(self):
        mib = 1 << 20
        total = 524288
        pair = cost.budget(total, 4096, 2)
        self.assertEqual(cost.INDEX, 6 * mib)
        self.assertEqual(pair["native"]["retained_postings"], 762 * mib)
        self.assertEqual(cost.nested_retention(total, 4096), 132 * mib)
        self.assertEqual(cost.nested_retention(total, 2048), 180 * mib)
        self.assertEqual(pair["saved"]["retained_plan"], mib // 2)
        self.assertEqual(pair["saved"]["scratch_raw_bytes"], 2 * mib)
        self.assertEqual(pair["saved"]["read_decoded_bytes"], 4 * mib)

    def test_partial_final_group(self):
        for cuts in range(1, 46):
            for width in (1, 2, 3, 16, 96):
                groups = [list(range(i, min(i + width, cuts))) for i in range(0, cuts, width)]
                outer = {g[0] for g in groups} - {0}
                extra = max(len(outer | set(g[1:])) for g in groups)
                self.assertEqual(cost.nested_retention(64 * cuts, 64, width), extra * cost.INDEX)

    def test_workload_accounting(self):
        grid = list(cost.sweep_grid())
        self.assertEqual(len(set(grid)), 26)
        self.assertEqual(sum(n // 2 for n, *_ in grid), 2916352)
        for n, shape, cut, sweeps in grid:
            p = cost.budget(n, cut, sweeps)
            native, saved = p["native"], p["saved"]
            self.assertEqual(saved["sorted_events"] * sweeps, native["sorted_events"])
            self.assertEqual(saved["posting_writes"] * 4096, cost.INDEX * n)
            self.assertGreater(native["raw_gather_bytes"], saved["raw_gather_bytes"])

    def test_reject_bad_inventory(self):
        for args in ((1, 2, 3), (65536, 0, 2), (16384, 2048, False)):
            with self.assertRaises(ValueError):
                cost.budget(*args)
        for args in ((31, 32, 1), (64, 64, False), (0, 64, 2)):
            with self.assertRaises(ValueError):
                cost.nested_retention(*args)

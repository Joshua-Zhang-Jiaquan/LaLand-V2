"""Generated clocks only. Small direct bootstrap and analytic reference cases."""

import json
from itertools import accumulate, product
from math import comb, fsum, inf, nan
import unittest

from sustained_rate import _interval, summarize


class Rates(unittest.TestCase):
    def test_one_ns_allowance_after_float_conversion(self):
        elapsed = [float(i * 50) for i in range(1, 121)]
        # Subtraction of two rounded marks at a large origin can exaggerate
        # the granularity error. The integer worker clock allows a 1 ns gap.
        elapsed[100] = (5050 * 10**9 - 1) / 1e9
        self.assertLess(elapsed[100] - elapsed[99], 50.0 - 1e-9)
        report = summarize([50.0] * 120, elapsed)
        self.assertEqual(report["synchronized"]["seconds"], 5000.0)
        elapsed[100] = (5050 * 10**9 - 2) / 1e9
        with self.assertRaises(ValueError):
            summarize([50.0] * 120, elapsed)

    def test_two_windows_with_five_full_rotation_cycles_each(self):
        updates = [1.] * 20 + [2.] * 40 + [5.] * 20 + [4.] * 40
        out = summarize(updates, list(accumulate(x + 0.5 for x in updates)))
        for clock, offset in (("synchronized", 0.0), ("wall", 0.5)):
            s = out[clock]
            self.assertEqual(s["first_40_positions_per_second"], 2097152 / (2 + offset))
            self.assertEqual(s["last_40_positions_per_second"], 2097152 / (4 + offset))

    def test_every_ordered_draw(self):
        for times in ((5,), (1, 3), (1, 5, 9), (2, 2, 3, 4), (1, 1, 2, 6, 13)):
            rates = sorted(75 / sum(x) for x in product(times, repeat=len(times)))
            expected = [rates[(k * len(rates) - 1) // 40] for k in (1, 39)]
            self.assertEqual(_interval(times, 75), expected)

    def test_dual_clock_binomial(self):
        # Two equally frequent ten-update durations, with a constant wall window.
        seconds = [3.] * 20 + [1.] * 50 + [2.] * 50
        marks = list(accumulate([11.] + [3.] * 19 + [2.5] * 100))
        report = summarize(seconds, marks)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(report["bootstrap"], dict(
            blocks=10, updates_per_block=10, vectors=92378, resamplings=10**10,
        ))
        self.assertEqual(report["positions_per_update"], 2097152)
        self.assertEqual((report["warmup"], report["first"], report["last"],
                          report["measured"]), (20, 21, 120, 100))
        self.assertEqual(report["positions"], 209715200)
        self.assertEqual(report["all_update_seconds"], 210.)
        self.assertEqual(report["worker_seconds"], 318.)
        self.assertEqual(report["worker_h100_hours"], 318 * 8 / 3600)
        self.assertEqual(report["all_update_h100_hours"], 210 * 8 / 3600)
        sync, wall = report["synchronized"], report["wall"]
        self.assertEqual(sync["block_seconds"], [10.] * 5 + [20.] * 5)
        self.assertEqual(wall["block_seconds"], [25.] * 10)
        for group, elapsed in ((sync, 150), (wall, 250)):
            self.assertEqual(group["seconds"], elapsed)
            self.assertEqual(group["h100_hours"], elapsed * 8 / 3600)
            self.assertEqual(group["positions_per_second"], 209715200 / elapsed)
        self.assertEqual(sync["min_block_positions_per_second"], 20971520 / 20)
        self.assertEqual(sync["max_block_positions_per_second"], 20971520 / 10)
        # K ~ Binomial(10, 1/2) long blocks. Only K=10,9 fall below
        # the 2.5th percentile rate, and the upper tail is symmetric in K.
        tail = sum(comb(10, k) for k in (10, 9))
        self.assertLess(tail / 1024, .025)
        self.assertGreater((tail + comb(10, 8)) / 1024, .025)
        self.assertEqual(sync["ci95"], [209715200 / 180, 209715200 / 120])
        self.assertEqual(wall["ci95"], [209715200 / 250] * 2)

    def test_fixed_windows_and_roundoff(self):
        seconds = [0.1] * 120
        marks = list(accumulate([1.0] * 20 + [0.1] * 100))
        marks[29] -= 5e-10
        report = summarize(seconds, marks)
        self.assertEqual(report["synchronized"]["seconds"], fsum(seconds[20:]))
        self.assertEqual(report["wall"]["seconds"], marks[-1] - marks[19])
        self.assertEqual(report["wall"]["block_seconds"], [
            marks[i + 10] - marks[i] for i in range(19, 119, 10)
        ])

    def test_invalid_clocks(self):
        updates = [1.] * 120
        wall = list(accumulate(updates))
        for i in (0, 19, 20, 119):
            bad = wall.copy()
            bad[i] -= 1e-6
            with self.assertRaises(ValueError):
                summarize(updates, bad)
        for key in range(2):
            for value in (False, 1, 0., -1., inf, nan, "1"):
                pair = [updates.copy(), wall.copy()]
                pair[key][0] = value
                with self.assertRaises(ValueError):
                    summarize(*pair)
            for malformed in (updates[:-1], updates + [1.], tuple(updates)):
                pair = [updates, wall]
                pair[key] = malformed
                with self.assertRaises(ValueError):
                    summarize(*pair)
        for offset in (0., -1e-11):
            bad = wall.copy()
            bad[54] = bad[53] + offset
            with self.assertRaises(ValueError):
                summarize([1e-12] * 120, bad)
        with self.assertRaises(ValueError):
            summarize([1e-319] * 120, wall)

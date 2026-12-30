"""Reconstruct projected stage times from the registered update counts."""

import json
import unittest

from calendar_review import outer_cost as outer
from calendar_review import timeline


def clocks(row, stream):
    extra = row["extra_seconds_fraction"]
    packed_seconds = 0.0 if row["free_packing"] else (464.11 / 77.25) / 417530
    calibration = 2 * 121 * 32 * 16384 * (packed_seconds + 1 / stream)

    def production(replay):
        seconds = (8833 + replay) * 32 * 16384 * packed_seconds
        seconds += 15936 * 16 / stream
        seconds += (2048 + replay) * 16 * 65536 / stream
        for width, steps in ((131072, 512), (262144, 256), (524288, 128)):
            seconds += (steps + replay) * 16 * width * (1 + extra) / stream
        return seconds

    arm = max(production(0) / (1 - row["reserve_fraction"]), production(1))
    return dict(
        calibration_h100_hours=calibration * 8 / 3600,
        pair_h100_hours=(calibration + 2 * arm) * 8 / 3600,
        wall_hours_one_node=(calibration + 2 * arm) / 3600,
        wall_hours_two_nodes=(calibration + arm) / 3600,
    )


class OuterCost(unittest.TestCase):
    def test_flat_case_matches_calendar_v1(self):
        p, s = timeline.historical("1b")
        for reserve in (0, 0.2):
            row = outer.scenario(0, reserve=reserve)
            rates = row["minimum_stream_positions_per_second"]
            for nodes, label in ((1, "one_node"), (2, "two_nodes")):
                original = timeline.projection(
                    "1b", packed=p, stream=s, reserve=reserve, other_cards=32 - 8 * nodes
                )
                self.assertAlmostEqual(
                    row["at_historical_proxy"]["wall_hours_" + label],
                    original["wave_wall_with_calibration"],
                )
                limits = original["forecast_limits"]
                self.assertAlmostEqual(rates["budget"], limits["phase_limit"])
                self.assertAlmostEqual(rates["calendar_" + label], limits["calendar_whole_waves"])

    def test_all_times_and_integer_bounds(self):
        report = outer.report()
        json.dumps(report, allow_nan=False)
        self.assertIs(report["measured"], False)
        self.assertIs(report["eligible_for_launch"], False)
        self.assertEqual(report["extra_time_above_width"], 65536)
        self.assertEqual(len(report["scenarios"]), 16)
        for row in report["scenarios"]:
            for k, v in clocks(row, 78270 * 77.25 / 464.11).items():
                self.assertAlmostEqual(row["at_historical_proxy"][k], v)
            rates = row["minimum_stream_positions_per_second"]
            self.assertAlmostEqual(clocks(row, rates["budget"])["pair_h100_hours"], 1600)
            for label in ("one_node", "two_nodes"):
                wall = "wall_hours_" + label
                self.assertAlmostEqual(clocks(row, rates["calendar_" + label])[wall], 120)
                minimum = rates["required_" + label]
                for speed, fits in ((minimum - 1, False), (minimum, True)):
                    costs = clocks(row, speed)
                    self.assertEqual(costs[wall] <= 120 and costs["pair_h100_hours"] <= 1600, fits)

    def test_fixed_table_and_free_packing_lower_bound(self):
        for extra, expected in ((0, 24565), (0.1, 26025), (0.25, 28215), (0.5, 31865)):
            rates = outer.scenario(extra)["minimum_stream_positions_per_second"]
            self.assertEqual(rates["required_two_nodes"], expected)
        fastest = outer.scenario(0, reserve=0, free_packing=True)["at_historical_proxy"]
        self.assertLess(fastest["wall_hours_two_nodes"], 120)
        self.assertGreater(fastest["pair_h100_hours"], 1600)

    def test_out_of_scope_inputs(self):
        for invalid in (-0.1, 0.2, True, float("nan")):
            with self.assertRaises(ValueError):
                outer.scenario(invalid)
        for options in ({"reserve": -0.1}, {"reserve": 1}, {"free_packing": 1}):
            with self.assertRaises(ValueError):
                outer.scenario(0, **options)
        impossible = outer.scenario(0, reserve=0.99)["minimum_stream_positions_per_second"]
        self.assertIsNone(impossible["required_two_nodes"])

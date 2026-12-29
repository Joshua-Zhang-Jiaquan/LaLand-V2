"""Cross-check against the existing projection, stage policy and physical update inventory."""

import ast
import json
import math
from pathlib import Path
import unittest

from calendar_review import timeline as t
from calendar_review.__main__ import reference, REPORT, formatted

PACKAGES = Path(t.__file__).resolve().parent.parent


def public_constant(module, name):
    tree = ast.parse((PACKAGES / module).read_text())
    return next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name
    )


def run(tier="1b", **kw):
    packed, stream = t.historical(tier)
    return t.projection(tier, **dict({"packed": packed, "stream": stream}, **kw))


class Timeline(unittest.TestCase):
    def test_reference(self):
        a = reference()
        self.assertIs(a["measured"], False)
        self.assertIs(a["eligible_for_launch"], False)
        self.assertEqual(REPORT.read_text(), formatted(a))

    def test_independent_contracts(self):
        stages = public_constant("confirmation_ops/policy.py", "STAGES")
        totals = public_constant("ops/controller.py", "PHASE_HOURS")
        self.assertEqual(
            (totals["confirmation"], totals["transfer"], sum(totals.values())), (2400, 1600, 7500)
        )
        self.assertEqual(t.CAP, public_constant("ops/controller.py", "CAP"))
        self.assertEqual(public_constant("transfer_qualify/protocol.py", "MARGIN"), 180)
        self.assertEqual(public_constant("transfer_qualify/protocol.py", "WORLD"), t.CARDS)
        cursor = 0
        segments = t.segments()
        for i, (width, (first, profile, last)) in enumerate(stages.items()):
            a, b = segments[2 * i : 2 * i + 2]
            self.assertEqual((a.width, b.width), (width, width))
            self.assertEqual(
                (cursor + 1, cursor + a.steps, cursor + a.steps + b.steps), (first, profile, last)
            )
            cursor = last
        self.assertEqual(cursor, 11778)

    def test_synthetic_fixture(self):
        values = [
            public_constant("transfer_qualify/fixture.py", k) for k in ("WIDTH", "BATCH", "STEPS")
        ]
        self.assertEqual(math.prod(values[:2]) * (1 + values[2]), t.SYNTHETIC)
        self.assertEqual(t.SYNTHETIC, 63438848)
        self.assertEqual(sum(z.replay for z in t.segments()), 16252928)
        self.assertEqual(run()["physical_update_positions"], 20286261248)
        self.assertEqual(run("200m")["physical_update_positions"], 60097517568)

    def test_earlier_projection(self):
        previous = json.loads(REPORT.with_name("transfer-projection.json").read_text())["cost"]
        new = run()
        self.assertAlmostEqual(
            previous["forecast_including_reserve"],
            new["planned_hours"] - new["minimum_calibration_hours_at_rates"],
        )
        self.assertAlmostEqual(
            previous["concurrent_wall_hours"], new["projected_concurrent_production_wall"]
        )
        self.assertAlmostEqual(
            previous["necessary_target_window"]["after_exclusive"],
            new["transfer_clock"]["after_exclusive"],
        )
        self.assertGreater(new["long_only_hours"], 1600)
        self.assertFalse(new["within_hours_at_assumed_rates"])

    def test_mixed_alignment(self):
        seg = t.segments()[1]
        self.assertEqual((seg.steps, seg.streamed, seg.replay), (8714, 254976, 0))
        self.assertEqual(seg.seconds(2, 4, 1), 8713 * 524288 / 2 + 254976 / 4)
        for s in t.segments()[2:]:
            self.assertEqual(s.packed, 0)
            self.assertEqual(s.width, 16384 * 2**s.doublings)

    def test_jobs(self):
        self.assertEqual(run()["jobs_without_pauses"], 26)
        self.assertEqual(run("200m")["jobs_without_pauses"], 66)
        self.assertEqual(run("200m")["minimum_calibration_hours_at_rates"], 0)
        self.assertEqual(run()["synthetic_common_min_minutes"], 85)

    def test_exact_floor(self):
        for tier, (limit, _) in t.PHASE.items():
            packed = t.historical(tier)[0]
            for r in (1, 0.9, 0.75):
                rate = t.thresholds(tier, packed=packed, retention=r)["phase_limit"]
                self.assertAlmostEqual(run(tier, stream=rate, retention=r)["planned_hours"], limit)
                self.assertLess(
                    run(tier, stream=math.ceil(rate), retention=r)["planned_hours"], limit
                )
                self.assertGreater(
                    run(tier, stream=math.floor(rate), retention=r)["planned_hours"], limit
                )

    def test_stream_threshold(self):
        self.assertEqual(math.ceil(run()["forecast_limits"]["phase_limit"]), 24565)
        self.assertEqual(math.ceil(run(retention=0.9)["forecast_limits"]["phase_limit"]), 34583)
        self.assertGreater(run(retention=0.9)["segments"][3]["physical_update_wall"], 48)
        self.assertIsNone(run(retention=0.9)["segments"][3]["min_minutes"])
        self.assertIsNone(run()["segments"][3]["min_minutes_reserve_stress"])
        self.assertEqual(run()["segments"][3]["min_minutes"], 2617)

    def test_arms_and_waves(self):
        for tier in t.PHASE:
            for cards in (0, 8, 16, 24):
                floors = run(tier, other_cards=cards)["forecast_limits"]
                rate = floors["calendar_whole_waves"]
                self.assertAlmostEqual(
                    run(tier, other_cards=cards, stream=rate)["wave_wall_with_calibration"],
                    t.WINDOW[tier],
                )
                self.assertLessEqual(floors["calendar_fluid"], rate)
        self.assertLess(run("200m", other_cards=16)["wave_wall_with_calibration"], 144)
        self.assertGreater(run("200m", other_cards=24)["wave_wall_with_calibration"], 144)

    def test_committed_cards(self):
        for cards in range(33):
            free = t.workers(cards)
            self.assertLessEqual(8 * free + cards, 32)
            self.assertGreater(8 * (free + 1) + cards, 32)
        self.assertIsNone(run(other_cards=25)["wave_wall_with_calibration"])
        self.assertIsNone(run(other_cards=32)["forecast_limits"]["minimum_with_fluid_schedule"])

    def test_no_double_charge(self):
        x = run()
        expected = (
            x["minimum_calibration_hours_at_rates"] + 2 * x["production_update_hours_per_arm"] / 0.8
        )
        self.assertAlmostEqual(x["planned_hours"], expected)
        self.assertGreater(x["remaining_after_replay"], 0)
        self.assertLess(run(reserve=0)["remaining_after_replay"], 0)

    def test_too_small_reserve(self):
        floor = run(reserve=0)["forecast_limits"]["phase_limit"]
        x = run(reserve=0, stream=floor)
        self.assertAlmostEqual(x["update_and_replay_hours"], 1600)
        self.assertLess(x["planned_hours"], 1600)
        self.assertAlmostEqual(
            x["wave_wall_with_calibration"], (1600 + x["minimum_calibration_hours_at_rates"]) / 16
        )
        y = run(reserve=0, stream=floor - 1)
        self.assertFalse(y["within_hours_at_assumed_rates"])

    def test_timeout_strict(self):
        self.assertEqual(t.timeout(900), 21)
        self.assertEqual(t.timeout(899), 20)
        self.assertEqual(t.timeout(1020, calibration=True), 21)
        self.assertIsNone(t.timeout(2880 * 60 - 1800))
        self.assertEqual(t.timeout(2880 * 60 - 1801), 2880)
        self.assertIsNone(t.timeout(120 * 60 - 720, observer=True))

    def test_exposure_sensitivity(self):
        self.assertFalse(run()["transfer_clock"]["possible_before_band_checks"])
        x = run(stream=25000)
        w = x["transfer_clock"]
        self.assertTrue(x["within_hours_at_assumed_rates"])
        self.assertTrue(w["possible_before_band_checks"])
        self.assertLess(w["maximum_fractional_delay_exclusive"], 0.2)
        self.assertGreater(1.2 * w["after_exclusive"], w["through_inclusive"])

    def test_packed_alone_infeasible(self):
        self.assertIsNone(run(packed=100)["forecast_limits"]["phase_limit"])

    def test_bad_inputs(self):
        for key, bad in (
            ("retention", [0, -1, 1.1, False]),
            ("stream", [0, math.inf, math.nan]),
            ("packed", [False, -1]),
            ("reserve", [-1, 1, True]),
            ("other_cards", [-1, 33, 8.0, True]),
        ):
            for value in bad:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    run(**{key: value})

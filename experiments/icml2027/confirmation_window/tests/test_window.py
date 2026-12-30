"""Synthetic clocks only. No project dependencies beyond the timing diagnostic."""

import io
import json
import math
import unittest
from unittest.mock import patch

from confirmation_window import project
from confirmation_window.__main__ import main


def simple(start=100, increment=0.125, delay=0):
    decisions = [start + i * increment for i in range(129)]
    return dict(decisions=decisions, records=[x + delay for x in decisions[1:]])


def panel(**kwargs):
    return {
        str(seed): {role: simple(**kwargs) for role in ("candidate", "control")}
        for seed in range(42, 45)
    }


def contains(windows, t):
    return any(first <= t <= last for first, last in windows)


def literal(clocks, t, bands, tol):
    """Independent linear search over steps and thresholds at one supplied target."""
    receipts = []
    for pair in clocks.values():
        slots = []
        for arm in pair.values():
            i = next((i for i, sample in enumerate(arm["decisions"]) if sample >= t), None)
            if not i:
                return False
            fraction = (i * 16 * 524288) / 1073741824
            band = sum(fraction >= edge for edge in bands[1:-1])
            cost = arm["records"][i - 1]
            if cost / t - 1 > tol or cost > t * (1 + tol) + 1e-12:
                return False
            slots.append((band, cost))
            receipts.append(cost)
        (a, x), (b, y) = slots
        if a != b or abs(x - y) / min(x, y) > tol + 1e-12:
            return False
    return max(t * 6, math.fsum(receipts)) <= 2400


class Window(unittest.TestCase):
    def check_at(self, clocks, target, expected, **kwargs):
        kwargs.setdefault("bands", [0, 0.5, 1])
        report = project(clocks, target=target, **kwargs)
        self.assertEqual(contains(report["necessary_windows"], target), expected)
        self.assertIs(report["target"]["passes_necessary_checks"], expected)
        return report["target"]

    def test_strict_start_inclusive_end(self):
        arms = panel()
        earlier = self.check_at(arms, 100, False)
        self.assertEqual(earlier["pairs"]["44"]["candidate"]["status"], "earlier_width")
        first = self.check_at(arms, math.nextafter(100, math.inf), True)
        self.assertEqual(first["pairs"]["43"]["control"]["step"], 11651)
        last = self.check_at(arms, 116, True)
        point = last["pairs"]["42"]["candidate"]
        self.assertEqual((point["step"], point["positions"], point["band"]), (11778, 10**10, 1))
        after = self.check_at(arms, math.nextafter(116, math.inf), False)
        self.assertEqual(after["pairs"]["42"]["candidate"]["status"], "unreached")
        self.assertEqual(
            project(arms, bands=[0, 1])["necessary_windows"], [[math.nextafter(100, math.inf), 116]]
        )

    def test_band_boundary_and_no_across_seed_restriction(self):
        arms = panel()
        arms["44"]["control"] = simple(start=100.125)
        cross = self.check_at(arms, 108, False)
        pair = cross["pairs"]["44"]
        self.assertEqual((pair["candidate"]["band"], pair["control"]["band"]), (1, 0))
        self.assertTrue(pair["matched_hours"])
        self.assertFalse(pair["same_band"])
        arms["44"]["candidate"] = simple(start=100.125)
        self.check_at(arms, 108, True)

    def test_single_outlying_arm_and_disjoint_clocks(self):
        arms = panel()
        arms["43"]["candidate"] = simple(start=116)
        result = project(arms, bands=[0, 1])
        self.assertFalse(result["timing_windows"])
        self.assertEqual(result["final_stage_after"], result["final_stage_through"])
        arms["43"]["candidate"] = simple(delay=4)
        check = self.check_at(arms, 108, False)
        self.assertFalse(check["pairs"]["43"]["matched_hours"])
        self.assertFalse(check["within_target"])

    def test_binary64_ratio_and_zero_tolerance(self):
        arms = panel(start=99.5, increment=1, delay=1.5)
        self.assertGreater(102 / 100 - 1, 0.02)
        self.assertEqual(100 * 1.02, 102)
        self.check_at(arms, 100, False)
        self.check_at(arms, math.nextafter(100, math.inf), True)
        report = project(arms, bands=[0, 1])
        self.assertEqual(report["necessary_windows"][0][0], math.nextafter(100, math.inf))
        self.assertEqual(
            project(panel(), bands=[0, 1], tolerance=0)["necessary_windows"],
            [[x, x] for x in simple()["decisions"][1:]],
        )

    def test_pin_development_can_run_longer_than_next_unforced_decision(self):
        arms = panel()
        arms["42"]["candidate"]["records"][0] = 105
        failed = self.check_at(arms, 100.125, False)
        self.assertEqual(failed["peak_record"], 105)
        self.assertEqual(failed["pairs"]["42"]["candidate"]["step"], 11651)
        later = self.check_at(arms, math.nextafter(100.125, math.inf), True)
        self.assertEqual(later["pairs"]["42"]["candidate"]["step"], 11652)

    def test_phase_ceiling_and_receipt_floor_are_distinct(self):
        arms = panel(start=399)
        at_limit = self.check_at(arms, 400, True)
        self.assertEqual(at_limit["crossing_hours_floor"], 2400)
        over = self.check_at(arms, math.nextafter(400, math.inf), False)
        self.assertTrue(over["timing_match"])
        self.assertFalse(over["within_target_ceiling"])
        charged = self.check_at(panel(start=399, delay=0.125), 400, False)
        self.assertTrue(charged["timing_match"] and charged["within_target_ceiling"])
        self.assertGreater(charged["crossing_hours_floor"], 2400)

    def test_unequal_stage_rates_with_replay_and_restart_jumps(self):
        arms = panel()
        bands = [0, 0.2, 0.5, 0.8, 1]
        for j, arm in enumerate(a for p in arms.values() for a in p.values()):
            # Eight-card elapsed seconds to cumulative trainer H100-hours.
            d = [153.2 + 0.08 * j]
            records = []
            for i in range(1, 129):
                extra = {1: 180, 2: 120, 3: 70, 121: 540}.get(i, 0)
                d.append(d[-1] + (94 + 0.3 * j + extra) / 450)
                records.append(d[-1] + (260 if i == 120 else 55 + j) / 450)
            arm.update(decisions=d, records=records)
        result = project(arms, bands=bands, tolerance=0.006)
        windows = result["necessary_windows"]
        self.assertGreater(len(windows), 1)
        points = {x for pair in arms.values() for arm in pair.values() for x in arm["decisions"]}
        points.update(x for bounds in windows for x in bounds)
        for x in points:
            for target in (math.nextafter(x, 0), x, math.nextafter(x, math.inf)):
                self.assertEqual(contains(windows, target), literal(arms, target, bands, 0.006))

    def test_invalid_inputs(self):
        for kwargs in (
            dict(bands=[]),
            dict(bands=[0, True]),
            dict(bands=[0, 0.5, 0.5, 1]),
            dict(bands=[0, 1], tolerance=0.020001),
            dict(bands=[0, 1], target=float("nan")),
            dict(bands=[0, 1], target=0),
        ):
            with self.assertRaises(ValueError):
                project(panel(), **kwargs)
        for damage in (
            lambda d: d.pop("43"),
            lambda d: d["42"].pop("candidate"),
            lambda d: d["44"]["control"].update(private="forbidden"),
            lambda d: d["42"]["candidate"]["records"].pop(),
            lambda d: d["42"]["candidate"]["decisions"].pop(),
            lambda d: d["42"]["candidate"]["decisions"].__setitem__(1, 100),
            lambda d: d["42"]["candidate"]["records"].__setitem__(1, 99),
            lambda d: d["43"]["candidate"]["records"].__setitem__(1, math.inf),
            lambda d: d["44"]["control"]["decisions"].__setitem__(0, True),
        ):
            arms = panel()
            damage(arms)
            with self.assertRaises(ValueError):
                project(arms, bands=[0, 1])

    def test_cli(self):
        scenario = dict(clocks=panel(), bands=[0, 1])
        for raw, code in (
            (json.dumps(scenario), 0),
            (json.dumps(dict(**scenario, target=100)), 1),
            ('{"bands":[0,1],' + json.dumps(scenario)[1:], 2),
            ("invalid", 2),
        ):
            out = io.StringIO()
            with (
                patch("sys.stdin", io.StringIO(raw)),
                patch("sys.stdout", out),
                patch("sys.stderr", io.StringIO()),
            ):
                self.assertEqual(main(), code)
            if code == 2:
                self.assertFalse(out.getvalue())
            else:
                self.assertTrue(json.loads(out.getvalue())["projection_only"])


if __name__ == "__main__":
    unittest.main()

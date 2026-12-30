"""Synthetic clocks plus the public, case-free arithmetic rehearsal."""

import ast
from pathlib import Path
import unittest
from unittest.mock import patch

import finalist_budget as f
from finalist_budget import sources

RATES = dict(ordinary=0.003, evaluation=0.025, final=0.05, save=0.012)


class Costs(unittest.TestCase):
    def test_schedule(self):
        tree = ast.parse((sources.HERE / "confirmation_ops/policy.py").read_text())
        (registered,) = (
            ast.literal_eval(x.value)
            for x in tree.body
            if isinstance(x, ast.Assign) and getattr(x.targets[0], "id", None) == "STAGES"
        )
        first = 1
        for width, last, _ in f.STAGES:
            self.assertEqual(registered[width], (first, first + 119, last))
            first = last + 1
        self.assertEqual(list(f.positions()), [4631290880, 2147483648] + [1073741824] * 3)
        self.assertEqual(sum(f.positions()), 10**10)
        self.assertEqual(f.START, 8926258176)

    def test_count_once(self):
        c = f.cadence(RATES, 1, scale_retrieval=False)
        self.assertEqual(
            {k: v for k, v in c.work.items() if k != "hour_alarm_step"},
            dict(
                launches=10, replays=5, reloads=25, writes=113, ordinary=90, full=13, repeat_131k=1
            ),
        )
        duplicate = 16384 * 32 + 16 * (65536 + 131072 + 262144 + 524288)
        hours = (
            (10**10 + duplicate) / (16384 * 32) * 0.003
            + 10 * 30 / 450
            + (113 + 25) * 0.012
            + 90 * 0.025
            + 14 * 0.05
        )
        self.assertAlmostEqual(c.base, hours, 9)
        self.assertAlmostEqual(c.extra_pin, 0.05 + 0.012)

    def test_clock_fences(self):
        c = f.cadence(RATES, 2, scale_retrieval=True)
        d, r = c.decisions, c.records
        self.assertEqual((len(d), len(r)), (129, 128))
        # One repeated 131K check at the 262K boundary. The separate
        # observer after 65K never enters these trainer times.
        u, save, launch = 16 * 2 * 0.003, 0.012, 30 / 450
        full131, full262, full524 = (0.025 + 0.025 * x for x in (8, 16, 32))
        self.assertAlmostEqual(d[1] - d[0], full262 + full131 + 2 * save + launch + u)
        self.assertAlmostEqual(d[2] - d[1], 3 * save + 2 * u)
        self.assertAlmostEqual(d[121] - d[120], full524 + 2 * save + launch + u)
        self.assertAlmostEqual(d[127] - d[126], 0.025 + save + u)
        self.assertAlmostEqual(c.base, r[-1] + 2 * save)
        for i, t in enumerate(r, 1):
            self.assertAlmostEqual(t - d[i], full524)

    def test_alarm_on_existing_pin(self):
        # Force the historic one-hour alarm onto update 128.
        rate = (1.001 - 2 * 30 / 450 - 7 * 0.012 - 0.05) / 129
        cost = f.cadence(dict(RATES, ordinary=rate), 1, scale_retrieval=False)
        self.assertEqual(cost.work["hour_alarm_step"], 128)
        self.assertEqual(cost.work["full"], 12)
        self.assertEqual(cost.work["writes"], 112)

    def test_window_is_not_completion(self):
        slow = f.flat(50000)
        self.assertAlmostEqual(slow.base, 10**10 / 50000 / 450)
        same = f.pair(slow, slow)
        self.assertGreater(same["necessary_windows"], 0)
        self.assertLess(same["headroom_after_max_extra_pin"], 0)
        self.assertFalse(same["projected_hours_within_limit"])
        split = f.pair(f.flat(400000), f.flat(300000))
        self.assertGreater(split["after_exclusive"], split["through_inclusive"])
        self.assertEqual(split["necessary_windows"], 0)
        self.assertTrue(split["projected_hours_within_limit"])

    def test_invalid_input(self):
        for n in (False, 0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                f.flat(n)
            with self.assertRaises(ValueError):
                f.cadence(RATES, n, scale_retrieval=True)
        with self.assertRaises(ValueError):
            f.cadence(dict(RATES, final=0.001), 1, scale_retrieval=False)

    def test_pins(self):
        with patch.object(sources, "MANIFEST", "0" * 64), self.assertRaises(ValueError):
            sources.load()
        with (
            patch.dict(sources.FILES, {"shortlist-38.json": "0" * 64}),
            self.assertRaises(ValueError),
        ):
            sources.load()

    def test_offline_receipt(self):
        result = f.report()
        saved = Path(f.__file__).with_name("projection.json")
        self.assertEqual(f.encode(result).encode(), saved.read_bytes())
        self.assertFalse(result["target_selected"] or result["selection_ready"])
        expected = {"s30-s27", "s30-s37", "s28-s27", "s28-s37"}
        for v in result["scenarios"].values():
            self.assertEqual(set(v["pairs"]), expected)
            for key, cost in v["pairs"].items():
                a, b = key.split("-")
                hours = sum(v["arms"][n]["completion_before_extra_pin"] for n in (a, b))
                self.assertAlmostEqual(cost["six_completion_hours_before_extra_pin"], 3 * hours)
        for arm, x in result["inputs"].items():
            lost = x["ordinary_513_to_2048"] + x["overhead_513_to_2048"]
            self.assertAlmostEqual(x["projected_2048"], x["exit_512"] + lost)
            self.assertAlmostEqual(2048 * f.BATCH / x["rate_from_2048"] / 450, x["projected_2048"])

    def test_documented_tables(self):
        import json

        directory = Path(f.__file__).parent
        receipt = json.loads((directory / "projection.json").read_bytes())
        rows = (directory / "README.md").read_text().splitlines()
        order = ["profile_rate", "rate_from_2048", "later_1x_flat_retrieval"]
        order += [f"later_{m}x" for m in f.SLOW]
        scenarios = receipt["scenarios"]
        self.assertEqual(set(scenarios), set(order))
        for pair in scenarios["profile_rate"]["pairs"]:
            cells = [pair.upper().replace("-", " / ")]
            for name in order:
                x = scenarios[name]["pairs"][pair]
                value = x["six_completion_hours_with_max_extra_pin"]
                highlight = x["necessary_windows"] and value <= 2400
                cells.append(f"**{value:.1f}**" if highlight else f"{value:.1f}")
            self.assertIn("| " + " | ".join(cells) + " |", rows)
        for arm, x in receipt["inputs"].items():
            cells = [arm.upper(), f'{x["profile_rate"]:,.0f}']
            for key in (
                "exit_512",
                "ordinary_513_to_2048",
                "overhead_513_to_2048",
                "projected_2048",
            ):
                cells.append(f"{x[key]:.4f}")
            cells.append(f'{x["rate_from_2048"]:,.0f}')
            self.assertIn("| " + " | ".join(cells) + " |", rows)
        for x in scenarios["later_1x"]["arms"].values():
            self.assertTrue(x["forced_524k_evaluation"] > 0.02 * x["decision_11778"])
            events = x["work"]
            self.assertEqual((events["ordinary"], events["full"], events["writes"]), (90, 13, 113))

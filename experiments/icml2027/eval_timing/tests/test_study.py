"""Synthetic counts, clocks, failure cases and the public aggregate replay."""

import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import eval_timing as study
import finalist_budget as budget

RATES = dict(ordinary=0.004, save=0.01, evaluation=0.05, final=0.21)


class Inventory(unittest.TestCase):
    def test_work_by_rank(self):
        for width in study.WIDTHS:
            rows = study.counts(width)
            self.assertEqual(len(rows), 8)
            self.assertEqual([r["natural"] for r in rows], [32] * 8)
            self.assertEqual([r["questions"] for r in rows], [64] * 8)
            self.assertEqual(sum(r["linked"] for r in rows), 32)
            self.assertEqual([r["prompts"] for r in rows], [24] * 4 + [16] * 4)
            constructed = [0] * 8 if width == 16384 else [6] * 4 + [4] * 4
            self.assertEqual([r["constructed"] for r in rows], constructed)
        for bad in (True, 16384.0, 32768, 1048576):
            with self.assertRaises(ValueError):
                study.counts(bad)

    def test_rank_totals_and_tail(self):
        rows = {j: [1, 1, 1, 1] for j in range(8)}
        rows[2][0] = 200
        rows[6][1] = 400
        # The longest worker takes 403 s. Summing task maxima would give 602 s.
        self.assertEqual(study.elapsed(65536, rows, tail_seconds=47), 1)
        small = {j: [1, 1, 1, 0] for j in range(8)}
        self.assertEqual(study.elapsed(16384, small, tail_seconds=0), 3 / 450)
        for width, data, tail in (
            (16384, rows, 0),
            (65536, small, 0),
            (65536, dict(list(rows.items())[1:]), 0),
            (65536, {False if i == 0 else i: v for i, v in rows.items()}, 0),
            (65536, rows, -1),
            (65536, rows, math.inf),
            (65536, rows, False),
            (65536, {**rows, 0: [1, 1, 1]}, 0),
            (65536, {**rows, 0: [True, 1, 1, 1]}, 0),
            (65536, {**rows, 0: [1, math.nan, 1, 1]}, 0),
        ):
            with self.assertRaises(ValueError):
                study.elapsed(width, data, tail_seconds=tail)

    def test_constructed_rows_price_and_prompt_normalization(self):
        costs = study.sensitivity(RATES, 0, 0)
        self.assertEqual(costs[0], RATES["final"])
        for cost in costs[1:]:
            self.assertAlmostEqual(cost, 0.21 + 6 * 0.05 / 32)
        # 24 prompt commits at the busiest rank. The 16K residual already
        # includes those 24. Only 24 * (width - 16384) positions are new.
        for w, f in zip(study.WIDTHS[1:], study.sensitivity(RATES, 0.25, 1, 2)[1:]):
            more = 24 * (w - 16384) * (0.16 / 4) / (24 * 16352)
            suffix = 6 * (2 * 0.05 / 32) * ((w - 256) + 3840) / 19968
            self.assertAlmostEqual(f, 0.21 + more + suffix)
        for args in ((1.01, 0), (0, -0.1), (True, 0), (0, 0, 0), (0, 0, math.inf)):
            with self.assertRaises(ValueError):
                study.sensitivity(RATES, *args)


class Repricing(unittest.TestCase):
    def test_recovers_existing_linear_scenario(self):
        costs = [0.05 + 0.16 * w / 16384 for w in study.WIDTHS]
        costs[0] = RATES["final"]
        actual = study.path(RATES, 2, costs)
        original = budget.cadence(RATES, 2, scale_retrieval=True)
        self.assertEqual(actual.work, original.work)
        self.assertAlmostEqual(actual.extra_pin, original.extra_pin)
        for field in ("decisions", "records", "stage_hours"):
            for x, y in zip(getattr(actual, field), getattr(original, field), strict=True):
                self.assertAlmostEqual(x, y, delta=1e-10)

    def test_trigger_order_and_no_double_charge(self):
        original = budget.cadence(RATES, 1, scale_retrieval=False)
        costs = [0.21 + x for x in (0, 1, 10, 100, 1000)]
        trial = study.path(RATES, 1, costs)
        self.assertEqual(len(trial.decisions), 129)
        self.assertEqual(len(trial.records), 128)
        for n, diff in enumerate([0, 2, 20, 210, 2000]):
            self.assertAlmostEqual(trial.stage_hours[n] - original.stage_hours[n], diff)
        for i, d in enumerate(trial.decisions):
            expected = 122 if i == 0 else 232 if i <= 120 else 1232
            self.assertAlmostEqual(d - original.decisions[i], expected)
            if i:
                self.assertAlmostEqual(trial.records[i - 1] - d, costs[-1])
        self.assertAlmostEqual(trial.extra_pin, costs[-1] + RATES["save"])
        for bad in (costs[:-1], [0.2] * 5, costs[:4] + [False], costs[:4] + [0.01]):
            with self.assertRaises(ValueError):
                study.path(RATES, 1, bad)

    def test_unmodified_pair_rules(self):
        a = study.path(RATES, 1, [0.21] * 5)
        for slow in (1, 2, 16):
            b = study.path(RATES, slow, [0.21] * 5)
            original = budget.pair(a, b)
            result = study.pair(a, b)
            self.assertEqual(result[1], original["timing_windows"])
            self.assertEqual(result[2], original["necessary_windows"])
            self.assertAlmostEqual(result[5], original["six_completion_hours_before_extra_pin"], 5)
            self.assertAlmostEqual(
                result[6], original["six_completion_hours_with_max_extra_pin"], 5
            )
            self.assertEqual(result[7], original["projected_hours_within_limit"])

    def test_public_output(self):
        with patch.object(study, "PIN", "0" * 64), self.assertRaises(ValueError):
            study.report()
        output = Path(study.__file__).with_name("sensitivity.json").read_text()
        data = study.report()
        self.assertEqual(data, json.loads(output))
        self.assertEqual(study.encode(data), output)
        self.assertIs(data["target_selected"], False)
        self.assertEqual(data["pairs"], ["s30-s27", "s30-s37", "s28-s27", "s28-s37"])
        rows = {tuple(row[:4]): row[-1] for row in data["rows"]}
        self.assertEqual(len(rows), len(data["rows"]))
        self.assertEqual(len(rows), 49)
        for pairs in rows.values():
            self.assertEqual(len(pairs), 4)
            for overlap, all_, n, widest, margin, base, high, fits in pairs:
                self.assertLessEqual(base, high)
                self.assertEqual(fits, high <= 2400)
                self.assertLessEqual(n, all_)
                if n:
                    self.assertTrue(overlap and widest > 0 and margin >= 0)
        table = Path(study.__file__).with_name("README.md").read_text()
        for p, b in ((0, 0), (0.25, 0.5), (0.5, 0.5), (0.5, 1), (1, 1)):
            cells = [f"{p:.0%}", f"{b:.0%}"]
            for pair in rows[p, b, 1, 1]:
                cost = f"{pair[6]:.1f}"
                cells.append(f"**{cost}**" if pair[2] and pair[7] else cost)
            self.assertIn("| " + " | ".join(cells) + " |", table)
        self.assertLess(rows[0.5, 1, 1, 1][2][4], 0)
        self.assertGreater(rows[0.5, 0.5, 1, 1][2][2], 0)
        self.assertGreater(rows[0.25, 0.5, 1, 16][2][1], 0)
        self.assertEqual(rows[0.25, 0.5, 1, 16][2][2], 0)

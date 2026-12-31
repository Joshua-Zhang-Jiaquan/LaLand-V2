"""Pure numerical checks and pinned aggregate consistency."""

import json
from pathlib import Path
import unittest

from stream_limits import audit


class TestAccounting(unittest.TestCase):
    def test_projection_difference_and_group_total(self):
        plain = 200_000_000_000_000
        mixed = plain - (65536 - 64) * 636_697_600
        total = (plain + mixed) * 4
        groups = {kind: dict(workers=n, answer_positions=[answers] * 2, matrix_flops=[value] * 2)
                  for kind, n, answers, value in (
                      ("PP", 4, 0, plain), ("PL", 2, 64, mixed), ("LP", 2, 64, mixed))}
        targets, once = audit.head_replay(groups, total)
        self.assertEqual(targets, 786688)
        self.assertEqual(once, 95_535_728.75)
        with self.assertRaisesRegex(ValueError, "totals"):
            audit.head_replay(groups, total + 1)
        groups["LP"]["matrix_flops"] = [mixed + 1] * 2
        with self.assertRaisesRegex(ValueError, "difference"):
            audit.head_replay(groups, total + 2)

    def test_time_premium_is_necessary(self):
        # Four units in every five stay. If removed units cost sixteen times
        # more, removing one unit saves 16/(16 + 4) of the original time.
        result = audit.budgets(1 / 5, audit.gap(5))
        self.assertAlmostEqual(result["relative_unit_cost_for_full_gap"], 16)
        self.assertAlmostEqual(result["relative_unit_cost_for_half_gap"], 8 / 3)
        self.assertEqual(result["gap_fraction_if_time_proportional"], 0.25)
        for value in (0.0, 1.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                audit.premium(value, 0.2)
            with self.assertRaises(ValueError):
                audit.gap(value)

    def test_phase_and_topology_guards(self):
        sample = {"phases": {"forward": {audit.CALLS: 1}, audit.REPLAY: {audit.CALLS: 3}},
                  audit.CALLS: 3}
        with self.assertRaisesRegex(ValueError, "phase sum"):
            audit.counts(sample, audit.CALLS)
        study = audit.load("stream_c4/work.json")
        single = next(r for r in study["studies"] if r["group"] == 4)
        single["variants"]["both"][1]["counts"]["backward"]["vocabulary_shape_mm"] = 8
        with self.assertRaisesRegex(ValueError, "retention control"):
            audit.tiny_controls(study)

    def test_all_receipts_and_price_bound(self):
        result = audit.report()
        saved = Path(__file__).resolve().parents[1] / "limits.json"
        self.assertEqual(json.loads(saved.read_bytes()), result)
        for row in result["arms"].values():
            self.assertAlmostEqual(sum(row["share_of_extra_calls"].values()), 1)
            m = row["all_grad_enabled_matrix"]["share_of_long_count"]
            c = row["all_grad_enabled_calls"]["share_of_long_count"]
            for i in range(101):
                # Assign any fraction of baseline time to either proxy.
                share = (i * m + (100 - i) * c) / 100
                bound = row["max_gap_fraction_flat_prices"] * row["long_time_fraction_for_parity"]
                self.assertLessEqual(share, bound + 1e-14)
            t = row["steady"]
            self.assertAlmostEqual(t["seconds_to_remove_for_parity"] / t["seconds_per_long_update"],
                                   t["long_time_fraction_for_parity"])

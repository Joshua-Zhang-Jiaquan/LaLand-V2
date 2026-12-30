"""Independent load bounds and frozen development inventory."""

from collections import Counter
from itertools import product
import json
import math
from unittest import TestCase

from calendar_review import remaining as r


class Remaining(TestCase):
    def test_inventory(self):
        report = r.report()
        raw = (r.RESULTS / "qualification/remaining-dec30.json").read_bytes()
        self.assertEqual(json.loads(raw), report)
        self.assertFalse(report["admission"] or report["live_allocations_known"])
        self.assertEqual(report["already_verified"] + len(r.PENDING) + 1, 38)
        self.assertEqual(report["scheduler_reconciliation_required"], "S33")
        self.assertEqual(report["remaining_positions"], 3758096384)
        self.assertEqual(report["screen_h100_hours"], 152)
        self.assertEqual(report["evaluation_h100_hours"], 12)
        trained = [t for t in report["tasks"] if t["positions"]]
        self.assertEqual(len(trained), 14)
        self.assertTrue(all(t["positions"] == 268435456 for t in trained))
        self.assertEqual([t["task"] for t in report["tasks"] if not t["positions"]], ["score-seed"])

    def test_limits_attain_lower_bound(self):
        snapshot = r.report()
        times = {row["task"]: row["minutes"] for row in snapshot["tasks"]}
        unit = math.gcd(*times.values())
        for key, plan in snapshot["assignments"].items():
            n = int(key)
            self.assertEqual(n, len(plan["workers"]))
            self.assertLessEqual(n * snapshot["worker_size"], snapshot["cap"])
            self.assertEqual(
                Counter(k for group in plan["workers"] for k in group), Counter(times.keys())
            )
            loads = [sum(times[t] for t in group) for group in plan["workers"]]
            self.assertEqual(loads, plan["loads"])
            self.assertEqual(max(loads), plan["minutes"])
            self.assertEqual(max(loads), math.ceil(sum(times.values()) / (n * unit)) * unit)

    def test_small_exhaustive(self):
        for costs in ((10, 7, 5, 3, 2), (2, 3, 4), (9, 8, 6, 5, 3, 3)):
            tasks = [dict(task=str(i), minutes=k) for i, k in enumerate(costs)]
            for n in (1, 2, 3):
                best = min(
                    max(sum(cost for cost, j in zip(costs, partition) if j == i) for i in range(n))
                    for partition in product(range(n), repeat=len(costs))
                )
                self.assertEqual(r.distribute(tasks, n)["minutes"], best)

    def test_invalid_slots_and_duplicates(self):
        tasks = r.inventory()
        for n in (0, 5, 1.0, True):
            with self.assertRaises(ValueError):
                r.distribute(tasks, n)
        for entry in (tasks[0], dict(task="test", minutes=-1)):
            with self.assertRaises(ValueError):
                r.distribute(tasks + [entry], 1)

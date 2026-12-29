"""Recompute raw inclusion without grouping by chunk or calling the positive operator."""

from collections import Counter
import json
from pathlib import Path
import unittest

from positive_tile import accounting, plan


class Work(unittest.TestCase):
    def test_per_query_enumeration(self):
        for chunk in (3, 8, 16):
            for tile in (1, 7, 32):
                for kind in accounting.ROUTES:
                    drawn = 0
                    exact_tokens = 0
                    count = Counter()
                    for cut in accounting.trace(128, 64, kind):
                        for p, holes in cut:
                            self.assertEqual(len(holes), min(p, 3))
                            self.assertEqual(len(set(holes)), len(holes))
                            self.assertTrue(all(0 <= h < p for h in holes))
                            for j in range(p):
                                if any(h // chunk == j // chunk for h in holes):
                                    count["visible_local_pages"] += 1
                                    count["contracted_local_pages"] += j not in holes
                                exact_tokens += j in holes
                            count["local_visits"] += len(set(h // chunk for h in holes))
                            drawn += 1
                    a = accounting.measure(128, chunk, 64, kind, tile=tile)
                    self.assertEqual(drawn, a["queries"])
                    self.assertEqual(
                        a["visible_local_pages"] - a["contracted_local_pages"], exact_tokens
                    )
                    for name, v in count.items():
                        self.assertEqual(v, a[name])

    def test_original_inventory(self):
        src = Path(accounting.__file__).resolve().parent.parent / "positive_online/cost.json"
        rows = json.loads(src.read_text())["rows"]
        prior = {(r["chunk"], r["route"]): r["trace"] for r in rows if r["positions"] == 524288}
        n = 0
        for item in json.loads(accounting.OUTPUT.read_text())["cases"]:
            if item["route"] == "repeated":
                continue
            base = prior[item["chunk"], "uniform" if item["route"] == "uniform" else "nearest"]
            for name in ("queries", "visible_local_pages", "contracted_local_pages"):
                self.assertEqual(item[name], base[name])
            self.assertEqual(item["local_visits"], base["partials"])
            n += 1
        self.assertEqual(n, 8)

    def test_mask_alignment(self):
        rows = (
            plan.Request(0, 3, (2,), True),
            plan.Request(0, 3, (0,), True),
            plan.Request(4, 3, (0,), True),
            plan.Request(4, 3, (1,), False),
        )
        v = plan.layout(rows, {0: 0, 4: 3})
        self.assertEqual(v.pages, (0, 1, 2, 4, 5))
        self.assertEqual(v.groups[0].selected, (0, 1, 4, 5, 7, 8))
        self.assertEqual(v.groups[0].retained, (0, 1, 1, 2, 4, 5))
        self.assertEqual(v.groups[0].projected, (0, 1, 1, 2, 3, 4))
        self.assertEqual(v.groups[1].retained, (3, 5))
        self.assertFalse(v.groups[1].projected)

    def test_no_cross_query_dispatch(self):
        self.assertEqual(plan.request(0, 4, 4, (3, 0), "factor"), plan.Request(0, 4, (0, 3), True))
        self.assertFalse(plan.request(0, 4, 7, (6, 3, 0), "factor").project)
        self.assertFalse(plan.request(0, 4, 4, (3,), "batch").project)

    def test_negative_control(self):
        ungrouped = accounting.measure(64, 16, 8, "uniform", mode="batch", tile=1)
        self.assertEqual(ungrouped["proposed_terms"], ungrouped["reference_terms"])
        alone = accounting.measure(64, 16, 8, "uniform", tile=1)
        self.assertGreater(alone["proposed_terms"], alone["reference_terms"])

    def test_duplicates(self):
        a = accounting.measure(256, 16, 64, "repeated", mode="batch")
        self.assertLess(a["distinct_requests"], a["local_visits"])
        self.assertEqual(a["projected_pages"], 0)
        self.assertEqual(a["proposed_terms"], 16 * a["direct_pages"])

    def test_invalid(self):
        for args in ((0, "batch"), (False, "factor"), (4, "full")):
            with self.assertRaises(ValueError):
                plan.settings(*args)
        for params in ((1, 4, "uniform"), (32, 3, "recent"), (64, 8, "actual")):
            with self.assertRaises(ValueError):
                list(accounting.trace(*params))
        with self.assertRaises(ValueError):
            plan.request(1, 5, 4, (), "batch")
        with self.assertRaises(ValueError):
            plan.request(1, 3, 4, (2, 2), "batch")

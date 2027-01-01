"""Offline checks of schedule exposure, aggregate bounds and the generated section."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import exposure_records as paper
from verify import inventory


class TestExposure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = paper.load()

    def test_pinned_bytes(self):
        for refs in (paper.SOURCES, paper.DESIGNS):
            for key in refs.copy():
                with self.subTest(key=key), patch.dict(refs, {key: "0" * 64}):
                    with self.assertRaises(ValueError):
                        paper.load()
        changed = deepcopy(self.data)
        changed[paper.PAIRED]["schedule_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            paper.render(changed)

    def test_accounting(self):
        total, extra, records, views = paper.reconcile(self.data)
        self.assertEqual((total["native_strict"], records), (68056, 2))
        self.assertEqual(total["ordinary_positions"], 128 * 12 * 524288)
        self.assertEqual(total["intact_strict"] - total["exchanged_strict"], 1015808)
        self.assertEqual(total["exchanged_strict"] - 68056, 1130496 + 40 * 4095)
        self.assertEqual(extra, dict(rows=6219736, groups=105, units=368808, eligible_lengths=10))
        self.assertEqual(sum(views["540 groups"].values()), 6600873)
        self.assertEqual(sum(views["645 groups"].values()), 6969681)
        self.assertEqual(views["645 groups"]["math"], 6245108 + 130012)

    def test_mismatched_inventory(self):
        for path in (
            (paper.HISTORY, "thresholds", "262144", "scheduled", "targets"),
            (paper.HISTORY, "quotas", "qa"),
            (paper.SHARDS, "training_groups"),
            (paper.SHARDS, "verified_baseline", "zh", "units"),
            (paper.SHARDS, "additional", "qa", "units"),
            (paper.SHARDS, "additional", "math", "eligible_lengths"),
            (paper.PAIRED, "min_target_distance"),
            (paper.PAIRED, "total", "replaced"),
        ):
            data = deepcopy(self.data)
            row = data
            for k in path[:-1]:
                row = row[k]
            if path[-1] == "eligible_lengths":
                row[path[-1]] = 1000
            else:
                row[path[-1]] += 1
            with self.subTest(path=path), self.assertRaises(ValueError):
                paper.reconcile(data)

    def test_consistent_totals_with_bad_geometry(self):
        # Preserve column sums while changing the boundary, tiling or native count.
        for field in (
            "intact_strict", "exchanged_strict", "measured", "crossed",
            "native_strict", "ordinary_positions", "replaced", "placed", "tails",
        ):
            data = deepcopy(self.data)
            p = data[paper.PAIRED]
            p["by_domain"]["math"][field] += 1
            p["total"][field] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                paper.reconcile(data)

    def test_appendix(self):
        text = paper.render(self.data)
        self.assertEqual(inventory(text), (1, 5))
        self.assertLessEqual(len(text.split()), 450)
        for token in (
            r"\label{app:source-exposure}", r"\label{tab:source-exposure}",
            "11,651--11,778", "805,306,368", "266,241", r"99.28\%",
            "Scheduled & 68,056 & 6,366 & 0.00845",
            "Intact & 2,378,160 & 2,291,896 & 0.29531",
            "Swapped & 1,362,352 & 1,284,280 & 0.16917",
            "645 groups & 6,969,681 & 6,375,120 & 0.86547",
        ):
            self.assertIn(token, text)
        paper.verify()

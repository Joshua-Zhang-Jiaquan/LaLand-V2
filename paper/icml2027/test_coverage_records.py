"""Check the source and count identities independently of the derived insert."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import coverage_records as c
import verify


class Coverage(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = c.load()

    def test_rows(self):
        text = c.render(self.data)
        self.assertIn("Sparse & 4 & 27 & 4 & 22 & 1 & 0", text)
        self.assertIn("Hybrid & 6 & 28 & 5 & 21 & 2 & 1", text)
        self.assertEqual(verify.inventory(text), (1, 2))

    def test_pins(self):
        for key in c.SOURCES:
            with patch.dict(c.SOURCES, {key: "d" * 64}), self.assertRaises(ValueError):
                c.load()

    def test_crossed_replay(self):
        records = deepcopy(self.data)
        records["route-control-37.json"] = records["route-control-38.json"]
        with self.assertRaises(ValueError):
            c.render(records)

    def test_change_counts(self):
        for key in ("first_to_next", "first_to_next_common_pool", "next_to_edited"):
            r = deepcopy(self.data)
            for row in (
                r["coverage-37.json"]["domains"]["english"],
                r["coverage-37.json"]["overall"],
            ):
                row[key]["full_top2"]["before"] += 1
            with self.assertRaises(ValueError):
                c.render(r)

    def test_outcome_preserving_margins(self):
        r = deepcopy(self.data)
        for row in (r["coverage-38.json"]["domains"]["chinese"], r["coverage-38.json"]["overall"]):
            grid = row["native_outcome_by_full_rank"]["next"]
            grid["projection_miss"]["1-2"] -= 1
            grid["selected"]["1-2"] += 1
        with self.assertRaises(ValueError):
            c.render(r)

    def test_original_gpu_counts(self):
        r = deepcopy(self.data)
        r["s37-sparse-s42.json"]["intervals"][-1]["development"]["domains"]["chinese"]["hit"] += 1
        with self.assertRaises(ValueError):
            c.render(r)

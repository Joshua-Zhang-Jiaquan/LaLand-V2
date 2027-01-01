"""Pinned offline replay, denominators, intervention signs and negative controls."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import arithmetic_records as paper
from verify import inventory


class Arithmetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = paper.load()

    def test_public_pins(self):
        for pins in (paper.SOURCES, paper.BOUNDARIES, paper.DESIGNS):
            for key in pins.copy():
                with self.subTest(key=key), patch.dict(pins, {key: "0" * 64}):
                    with self.assertRaises(ValueError):
                        paper.load()
        d = deepcopy(self.data)
        d[paper.PAIR]["paired_models"]["exact"]["interval"][0] = -0.1
        with self.assertRaises(ValueError):
            paper.render(d)

    def test_contrasts(self):
        a, b, exact, credit, loss = paper.reconcile(self.data)
        for row in (a, b):
            self.assertEqual(row["exact"] + row["d1"] + row["d2"] + row["d3"], 160)
            self.assertEqual(row["first"] + row["d1"], 160)
            self.assertAlmostEqual(row["delta"][0], row["off"] - row["loss"])
        self.assertEqual(exact, (-0.05, -0.125, 0))
        self.assertEqual(credit, (-0.025, -0.075, 0))
        self.assertEqual(tuple(round(v, 4) for v in loss), (0.3730, 0.2006, 0.5595))
        self.assertEqual(tuple(round(v, 4) for v in a["delta"]), (0.2453, 0.1564, 0.3321))
        self.assertEqual(tuple(round(v, 4) for v in b["delta"]), (0.4741, 0.3494, 0.6089))

    def test_reject_changed_evidence(self):
        f1 = paper.SINGLE["F1"]
        d = (paper.DIGITS, "readers", "F1", "by_language", "all", "live")
        for path, value in (
            ((paper.PAIR, "baseline_receipt"), "0" * 64),
            ((paper.PAIR, "paired_models", "exact", "gain"), 0.05),
            ((paper.ANCHOR["F2"], "reported_gate"), False),
            ((f1, "version"), "legacy"),
            ((f1, "results", "all", "live", "joint"), 3),
            ((f1, "results", "chinese", "live", "both_pages"), 79),
            ((f1, "results", "english", "live", "alternative_on_selected_page"), 1),
            ((*d, "wrong_3"), 24),
            ((*d, "non_digit_1"), 2),
            ((*d, "correct_nll"), 0.05),
            ((paper.DIGITS, "resampling", "seed"), 2027),
            ((paper.DIGITS, "contrasts", "F2", "linear_off", "first_nll", 0), -0.4741),
            ((paper.MATCH, "digit_hash"), "1" * 64),
            ((paper.MATCH, "readers", "F1", "english", "live", "assignment_credit"), 0.5),
            ((paper.MATCH, "contrasts", "F2_vs_F1", "assignment_credit", 1), 0.1),
        ):
            obj = deepcopy(self.data)
            row = obj
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                paper.reconcile(obj)

    def test_section(self):
        text = paper.render(self.data)
        self.assertEqual(inventory(text), (1, 8))
        self.assertLessEqual(len(text.split()), 390)
        for s in (
            r"\label{app:arithmetic}", "137,920 to 255,552", "All gaps were below 262,144",
            "Exact sums & 8/160 & 0/160", "Joint exact & 2/40 & 0/40",
            "46, 81, 25 & 79, 77, 4", "Four individual wins & 22/40 & 15/40",
            "Assignment credit & 40/40 & 39/40", "Only the offline scorer",
            r"0.2453\,[0.1564,0.3321]", r"0.4741\,[0.3494,0.6089]",
        ):
            self.assertIn(s, text)
        paper.verify()

"""Offline arithmetic tests with perturbed bills, workers and bookings."""

from fractions import Fraction as F
from math import ceil
import unittest

from stage_outlook import TRIALS, window
from state_admission import optimum, replay
from state_corridor import (
    CASES_USED, EXPOSURE, LAST, SEC, STOPS, balances, bounds,
    last_upper, middle, minutes, terms, threshold,
)


class Limits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.room = balances()

    def test_public_bills(self):
        self.assertEqual(self.room["diagnostic_cost"] * 3600, 8 * 397)
        self.assertEqual(self.room["qr7_hold"] * 3600, 5510400)
        self.assertEqual(self.room["campaign"] * 3600, 17199192)
        self.assertEqual([self.room[k] * 3600 for k in ("screen", "finalist", "reserve")],
                         [1177824, 405536, 1883144])

    def test_middle_witness(self):
        for n, expected in ((2, 106209), (4, 256554)):
            room = self.room["finalist"]
            best = threshold(n, "illustrative", room)
            self.assertEqual(best, expected)
            for r in (best - 1, best):
                rows = middle("illustrative", r, r)
                peak, order, _ = optimum(n, rows)
                self.assertEqual(peak, replay(n, rows, order)[0])
                self.assertEqual(peak <= room, r == best)
            for s in STOPS[1::2]:
                p = terms("illustrative", s)[0]
                self.assertEqual(tuple(minutes(p, best, k) for k in (False, True)),
                                 window(TRIALS[s], best))
        self.assertIsNone(middle("illustrative", 10000, 250000))
        self.assertIsNone(middle("higher_overhead", 100000, 14000000))
        self.assertEqual(minutes(60 * 100000, 105000, False), 21)

    def test_asymmetric_and_redo(self):
        x = "illustrative"
        room = self.room["finalist"]
        self.assertEqual(threshold(2, x, room, anchor=100000), 113098)
        self.assertEqual(threshold(2, x, room, ratio=F(4, 5)), 119654)
        self.assertEqual(threshold(2, x, room, preferred=True), 114852)
        self.assertEqual(threshold(2, x, room - 4), 110823)
        original = bounds(2, x, self.room)
        redo = bounds(2, x, self.room, 4)
        self.assertEqual(original["screen"], redo["screen"])
        self.assertEqual(redo["need"] - original["need"], 4 / (F(21, 20) + F(2, 392)))
        with self.assertRaises(ValueError):
            bounds(2, x, self.room, -4)

    def test_credit_and_opening(self):
        for case in CASES_USED:
            for n in (2, 4):
                b = bounds(n, case, self.room)
                self.assertEqual(b["screen"] + b["finalist"] + b["need"], 500)
                self.assertGreaterEqual(F(n * EXPOSURE[524288], SEC * b["mean_max"]), b["need"])
                self.assertLess(F(n * EXPOSURE[524288], SEC * (b["mean_max"] + 1)), b["need"])
                _, v, t = terms(case, LAST[0])
                for factor, key in ((1, "open_rate"), (F(11, 10), "open_cushion")):
                    self.assertLessEqual(factor * (v / b[key] + t), 510 * 60)
                    self.assertGreater(factor * (v / (b[key] - 1) + t), 510 * 60)
                self.assertGreaterEqual(n * last_upper(case, b["profile_max"]), b["need"])
                self.assertLess(n * last_upper(case, b["profile_max"] + 1), b["need"])

    def test_tail_independent_of_opening(self):
        q = 57000
        # 120 useful steps, 8 useful steps plus two replays and 5% tail overhead.
        booked = ceil(45 + 1.45 * 8 * 16 * 524288 / q / 60)
        self.assertEqual(booked, 74)
        per_student = (F(120 * 16 * 524288, q) + F((booked - 28) * 60, 1) / F(13, 10)) / SEC
        self.assertEqual(last_upper("illustrative", q), per_student)
        self.assertLess(bounds(2, "illustrative", self.room)["cap_57"], 500)
        b = bounds(2, "higher_overhead", self.room)
        self.assertLess(b["profile_max"], b["open_rate"])
        p, v, t = terms("higher_overhead", LAST[1])
        self.assertEqual((v / p, t), (F(7, 5), 55 * 60))
        self.assertLess(F(p, b["open_rate"] * 60), 26)
        self.assertEqual(last_upper("higher_overhead", 2000000), F(120 * 16 * 524288, 2000000 * SEC))


if __name__ == "__main__":
    unittest.main()

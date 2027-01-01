import argparse
from fractions import Fraction as F
from functools import lru_cache
from math import ceil
from pathlib import Path
import unittest

import state_admission as a
import state_corridor as c
import state_mixed as m
import state_three as s
from state_three.__main__ import decimal_rate, render


def enumerate_orders(chains):
    """Independent forward DP over three distinct students and all legal orders."""
    @lru_cache(None)
    def optimum(done):
        spend = sum(sum(x for x, _ in row[:d]) for row, d in zip(chains, done))
        results = []
        for i, d in enumerate(done):
            if d < len(chains[i]):
                next_done = done[:i] + (d + 1,) + done[i + 1:]
                results.append(max(spend + chains[i][d][1] + 45, optimum(next_done)))
        return min(results, default=0)

    best = optimum((0, 0, 0))
    assert optimum.cache_info().currsize == 125
    return best


class Bounds(unittest.TestCase):
    def test_budget(self):
        room = s.opening()
        self.assertEqual([room[k] for k in ("screen", "finalist", "reserve")],
                         [147228, 50692, 235393])
        self.assertEqual(room["qr7"], 4 * 2870 * 60)
        self.assertEqual(room["graph"], 150 * 60)
        self.assertEqual(room["campaign"] + room["qr7"] + F(4321632, 8), 7500 * s.SEC)
        self.assertEqual(room["diagnose"] + F(195672, 8), 500 * s.SEC)
        self.assertLess(3 * 180 * 60 + 45, room["finalist"])
        self.assertGreater(3 * 300 * 60 + 45, room["finalist"])

    def test_mandatory_counts_and_exposure(self):
        row = s.waves("illustrative")
        self.assertEqual(sum(w.p for w in row), 10**10)
        self.assertEqual(row[1].p, 8713 * 32 * 16384 + 16 * 15936)
        self.assertEqual([w.saves for w in row[:4]], [3, 70, 3, 17])
        self.assertEqual([w.text for w in row[:4]], [0, 65, 0, 16])
        self.assertEqual(sum((w.full for w in row[:4]), ()),
                         (16384,) * 7 + (65536, 65536, 131072))
        self.assertEqual(row[0].v, (120 * F(21, 20) + F(11, 5)) * 32 * 16384)
        self.assertEqual(row[1].v, row[1].p * F(21, 20) + 2 * 32 * 16384)
        for case, minutes in zip(s.SCENARIOS, (0, 89, 174)):
            self.assertEqual(sum(w.t for w in s.waves(case)[:4]), 60 * minutes)

    def test_prior_accounts_and_models(self):
        old = c.balances()
        for phase in ("screen", "finalist", "reserve"):
            self.assertEqual(s.opening()[phase], old[phase] * c.SEC)
        for case in c.CASES_USED:
            for stop, w in zip(a.STOPS + c.LAST, s.waves(case)[4:], strict=True):
                self.assertEqual((w.p, w.v, w.t), c.terms(case, stop))
            for n in (2, 4):
                result = s.middle(n, case)
                prior = c.bounds(n, case, old)
                self.assertEqual(result["bills"], prior["billed_rate"])
                self.assertEqual(result["booking"], c.threshold(n, case, old["finalist"]))
                current = s.bounds(n, case)
                self.assertEqual(prior["cap_57"], current["loose"])
                self.assertLess(current["cap"], current["loose"])
                self.assertEqual(prior["open_rate"], current["opening"])
                self.assertEqual(prior["open_cushion"], current["cushion"])
        for n in (2, 4):
            self.assertEqual(s.middle(n, "optimizer_only")["booking"], a.rate_floor(n, old["finalist"]))

    def test_mixed_stack(self):
        for case, model in zip(s.SCENARIOS, (m.ZERO, m.EXAMPLE)):
            for fixed in (None, s.previous_rate(), 190000):
                original = m.limits(model, fixed)
                current = s.middle(4, case, fixed)
                self.assertEqual(current, {k: original[k] for k in current})
        self.assertEqual(s.middle(3, "illustrative", s.previous_rate())["booking"], 279631)
        self.assertIsNone(s.middle(3, "illustrative", 41000)["booking"])
        self.assertIsNone(s.middle(3, "illustrative", 1)["first"])

    def test_staggered_three_students(self):
        for case in s.SCENARIOS:
            for key in ("screen", "finalist"):
                group = s.waves(case)[:4] if key == "screen" else s.waves(case)[4:8]
                for fixed in ((None,) if key == "screen" else (None, s.previous_rate())):
                    q = (s.bounds(3, case)["early_fit"] if key == "screen"
                         else s.middle(3, case, fixed)["booking"])
                    for r in (q - 1, q):
                        rows = s._chains(3, group, r, fixed)
                        need = enumerate_orders(rows)
                        self.assertEqual(need, m.peak(rows))
                        self.assertEqual(need <= s.opening()[key], r == q)

    def test_nonmonotone_rounded_window(self):
        # In this extreme case, paying the bills and holds still misses a minute ceiling.
        q = s.previous_rate()
        g = s.waves("higher_overhead")[4:8]
        relaxed = s._chains(4, g, 8195896, q, True)
        self.assertLessEqual(m.peak(relaxed), s.opening()["finalist"])
        self.assertIsNone(s._chains(4, g, 8195896, q))
        expected = ceil(g[-1].v / (47 * 60 - g[-1].t))
        self.assertEqual(s.middle(4, "higher_overhead", q)["booking"], expected)
        self.assertIsNone(s._chains(4, g, expected - 1, q))
        self.assertLessEqual(m.peak(s._chains(4, g, expected, q)), s.opening()["finalist"])

    def test_exact_anchor_exhausts_262_opening(self):
        a, b, c, _ = s.waves("illustrative")[4:8]
        # At equality even infinitely fast peers leave no variable work for 262K.
        remaining = m.BUDGET - m.LAST - 3 * (a.t + b.t) - 2 * c.t
        cutoff = (a.v + b.v) / remaining
        self.assertIsNone(s.middle(3, "illustrative", cutoff)["booking"])
        self.assertIsNotNone(s.middle(3, "illustrative", cutoff + F(1, 1000))["booking"])

    def test_credit_cap(self):
        for n in (2, 3, 4):
            for case in c.CASES_USED:
                b = s.bounds(n, case)
                self.assertEqual(b["need"] + b["screen"] + b["finalist"], 500)
                self.assertEqual(b["cap"], 500 - b["need"] + n * c.last_upper(case, 57000))
                q = b["profile_max"]
                self.assertGreaterEqual(n * c.last_upper(case, q), b["need"])
                self.assertLess(n * c.last_upper(case, q + 1), b["need"])
                if case == "higher_overhead":
                    self.assertLess(q, b["opening"])
        x = s.bounds(3, "illustrative")
        self.assertLess(x["cap"], 500)
        self.assertGreater(x["loose"], 500)
        self.assertTrue(70 < x["fixed_limit"] < 71)
        self.assertEqual(x["profile_max"], 53971)

    def test_inputs_and_render(self):
        for value in ("-1", "0", "NaN", "1e20", "1/2", "0.0", "1" * 10000):
            with self.assertRaises(argparse.ArgumentTypeError):
                decimal_rate(value)
        for n, q in ((2, 1234), (5, None), (3, False), (3, 1.5), (3, 0)):
            with self.assertRaises(ValueError):
                s.middle(n, "illustrative", q)
        self.assertEqual(decimal_rate("120000.25"), F(480001, 4))
        self.assertIn("Caller scenario", render(F(480001, 4)))
        self.assertEqual(render(), Path(s.__file__).with_name("TABLES.md").read_text())

import unittest
from math import inf, nan
from state_cost import EXPOSURE, frontier, optimizer, last_admission


class TestCosts(unittest.TestCase):
    def setUp(self):
        self.room = dict(screen=330.0, finalist=75.0, reserve=490.0)

    def test_curriculum(self):
        self.assertEqual(sum(EXPOSURE.values()), 10**10)
        self.assertEqual(EXPOSURE[16384], 4631290880)
        self.assertEqual(EXPOSURE[65536], 2147483648)
        self.assertEqual([EXPOSURE[k] for k in (131072, 262144, 524288)], [2**30] * 3)
        self.assertEqual(optimizer(524288, 4, 2**30), 32 / 3600)

    def test_phase_limits_and_round_floor(self):
        r = frontier(self.room)
        # Exactly the minimum rate in each phase would exhaust that phase.
        self.assertAlmostEqual(r["maximum_round_rate"], 32e10 / (3600 * 500))
        for phase, widths in (
            ("screen", (16384, 65536)),
            ("finalist", (131072, 262144)),
            ("reserve", (524288,)),
        ):
            rate = r["minimum_rates"][phase]
            self.assertAlmostEqual(
                sum(optimizer(w, 4, rate) for w in widths), self.room[phase]
            )
            self.assertAlmostEqual(
                frontier(self.room, paid_factor=1.05)["minimum_rates"][phase],
                1.05 * rate,
            )
        self.assertTrue(r["floor_possible_by_capacity"])
        smaller = frontier(
            dict(screen=170, finalist=200, reserve=130), paid_factor=1.05
        )
        self.assertLess(smaller["potential_credit_ceiling"], 500)
        self.assertFalse(smaller["floor_possible_by_capacity"])

    def test_staggered_holds(self):
        a = last_admission(self.room)
        b = last_admission(self.room, simultaneous=4)
        self.assertEqual(
            (a["first_profile_reservation"], a["last_profile_reservation"]), (24, 40)
        )
        self.assertEqual(
            (b["first_profile_reservation"], b["last_profile_reservation"]), (96, 160)
        )
        self.assertTrue(a["initial_profile_fits"])
        self.assertFalse(b["initial_profile_fits"])
        self.assertIsNone(b["rate_131_before_final_admission"])
        self.assertAlmostEqual(
            optimizer(131072, 4, a["rate_131_before_final_admission"]), 34.9
        )
        self.assertAlmostEqual(b["room_at_524_entry"], 490 - 272 - 0.1)
        self.assertIsNone(
            last_admission(dict(self.room, finalist=40.1))[
                "rate_131_before_final_admission"
            ]
        )

    def test_bad_forecasts(self):
        for value in (True, 0.9, -3, inf, nan):
            with self.assertRaises(ValueError):
                frontier(self.room, paid_factor=value)
        for workers in (True, 1, 3, 5, 4.0):
            with self.assertRaises(ValueError):
                frontier(self.room, workers=workers)
        for count in (True, 0, 5, 2.0):
            with self.assertRaises(ValueError):
                last_admission(self.room, simultaneous=count)
        for room in (
            dict(self.room, other=1),
            dict(reserve=10),
            dict(self.room, screen=nan),
        ):
            with self.assertRaises(ValueError):
                frontier(room)
        state = frontier(dict(self.room, finalist=-1))
        self.assertFalse(state["floor_possible_by_capacity"])
        self.assertIsNone(state["minimum_rates"]["finalist"])


class TestInputs(unittest.TestCase):
    def test_ledger_clock_uses_only_prior_charges(self):
        from state_cost.__main__ import freeze, digest

        rows = {"F1": [dict(through=10882), dict(through=11002), dict(through=11394)]}
        expected = digest(freeze(rows))
        rows["F1"][2]["minutes"] = 75
        self.assertEqual(digest(freeze(rows)), expected)
        with self.assertRaises(ValueError):
            freeze({"F1": rows["F1"][:1]})
        with self.assertRaises(ValueError):
            freeze({"F1": rows["F1"][1:]})

    def test_unclosed_qualification_blocked(self):
        from state_cost import summarize

        with self.assertRaises(ValueError):
            summarize({"F1": [{}, dict(billed_ms=None)]}, forecast=None)

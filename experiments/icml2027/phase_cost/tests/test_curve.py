from copy import deepcopy
import math
import unittest

from phase_cost import curve as c


class Budget(unittest.TestCase):
    def setUp(self):
        self.data = [c.read(c.HERE / n, h) for n, h in c.PINS.items()]

    def test_direct_cost(self):
        result = c.forecast(*self.data)
        self.assertAlmostEqual(result["after_65_if_successful"], 279.16217123758)
        self.assertLess(result["after_65_if_successful"], c.FLOOR)
        self.assertAlmostEqual(result["same_rate_end"], 670.323376933786)
        self.assertEqual(
            result["after_65_available_budget"], {"finalist": 452.26, "reserve": 700}
        )
        self.assertAlmostEqual(
            result["admitted_hours_before_restart"]
            + result["newly_saved_provisional_hours"],
            184.7335926074725,
        )
        qualified = result["qualification_reservations"]
        self.assertEqual(
            [v["max_billed_all"] for v in qualified.values()], [96, 160, 272]
        )
        self.assertEqual(
            sum(v["positions_per_arm"] for v in qualified.values()),
            120 * 16 * (131072 + 262144 + 524288),
        )

    def test_frontiers_and_reciprocals(self):
        r = c.build()
        self.assertAlmostEqual(
            r["reference_harmonic_rate"],
            4 / sum(1 / v for v in r["last128_rates"].values()),
        )
        earlier = 0
        for factor, rule in r["frontier_by_billed_to_optimizer_ratio"].items():
            k = float(factor)
            v = rule["minimum_joint_rate_131_262"]
            self.assertGreater(v, earlier)
            earlier = v
            self.assertAlmostEqual((4 * 8 * 2**31 / 3600) * k / v, 452.26)
            self.assertAlmostEqual(
                (4 * 8 * 2**30 / 3600) * k / rule["minimum_rate_524"], 700
            )
            for row in rule["scenarios"]:
                x, y = row["positions_per_second_131"], row["minimum_rate_262"]
                self.assertAlmostEqual(
                    (4 * 8 * 2**30 / 3600) * k * (1 / x + 1 / y), 452.26
                )
                self.assertEqual(x >= y, row["same_rate_at_both_fits"])

    def test_exhausted_phase(self):
        self.data[2]["cost"]["before"]["finalist"] = 499
        v = c.forecast(*self.data)["frontier_by_billed_to_optimizer_ratio"]["1.0"]
        self.assertTrue(all(u["minimum_rate_262"] is None for u in v["scenarios"]))
        self.data[2]["cost"]["before"]["finalist"] = 500
        with self.assertRaises(ValueError):
            c.forecast(*self.data)

    def test_reject_malformed(self):
        for key, value in (
            ("seconds", math.nan),
            ("optimizer_hours", 0),
            ("positions_per_second", 0),
        ):
            other = deepcopy(self.data)
            other[0]["readers"]["F2"][-1][key] = value
            with self.assertRaises(ValueError):
                c.forecast(*other)
        self.data[0]["readers"]["H1"].pop(0)
        with self.assertRaises(ValueError):
            c.forecast(*self.data)
        for x, y in ((0, 1), (1, 0.9), (8, math.nan), (math.inf, 1)):
            with self.assertRaises(ValueError):
                c.uniform_minimum(2**30, x, y)

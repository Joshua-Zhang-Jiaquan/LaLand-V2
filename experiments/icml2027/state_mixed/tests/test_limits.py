"""Synthetic traces, exact arithmetic and an exhaustive interleaving check."""

from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from generated_device.verify_result import validate as numerical
from sustained_protocol import validate as profile
from sustained_protocol.tests.test_report import fake
from state_mixed import (BUDGET, EXAMPLE, N, SLACK, ZERO, intervals, limits,
                         peak, uniform)
from state_mixed.__main__ import backward, load, report


def enumerate_two(left, right, spent=0):
    if not left and not right:
        return 0
    costs = []
    for a, b in ((left, right), (right, left)):
        if a:
            actual, hold = a[0]
            rest = enumerate_two(a[1:], b, spent + actual)
            costs.append(max(rest, spent + hold + SLACK))
    return min(costs)


class Limits(unittest.TestCase):
    def test_reverse_schedule(self):
        a = intervals(ZERO, 78500, 210000)
        b = intervals(EXAMPLE, 420000, 300000)
        for left, right in ((a, b), (b, b), ([(3, 8), (9, 10)], [(6, 6), (1, 25)])):
            self.assertEqual(peak([left, right]), enumerate_two(left, right))

    def test_equal_rate_baseline(self):
        x, y = uniform()
        self.assertEqual((x["first"], x["bills"], x["booking"]), (131558, 169454, 177809))
        self.assertEqual((y["bills"], y["booking"]), (256212, 256554))

    def test_independent_last_opening_and_bill(self):
        d = 78500
        z = limits(ZERO, d)
        self.assertEqual((z["first"], z["second"], z["bills"]), (169818, 116038, 203065))
        for n, budget, key in ((3, 50692 - 18045, "first"), (4, 50692, "second"),
                               (7, 50692, "bills")):
            self.assertLessEqual(F(N, d) + F(n*N, z[key]), budget)
            self.assertGreater(F(N, d) + F(n*N, z[key]-1), budget)
        # Three earlier 262K openings precede the last. A stage-wise order
        # attains this lower limit with the D2 131K rate fixed.
        q = z["booking"]
        self.assertEqual(q, 249420)
        lower = F(N, d) + F(3 * (N + 120 * 16 * 262144), q-1) + 18045
        self.assertGreater(lower, BUDGET)
        spent = 0
        rows = [intervals(ZERO, rate, q) for rate in (d, q, q, q)]
        for stage in zip(*rows):
            for cost, hold in stage:
                self.assertLessEqual(spent + hold + SLACK, BUDGET)
                spent += cost

    def test_bounds_and_empty_room(self):
        self.assertEqual(limits(ZERO, 78500, 250000)["booking"], 248190)
        self.assertEqual(limits(EXAMPLE, 78500)["booking"], 518975)
        self.assertIsNone(limits(EXAMPLE, 78500, 250000)["booking"])
        self.assertIsNone(limits(ZERO, 16000)["booking"])
        with self.assertRaises(ValueError):
            limits(ZERO, 0)
        with self.assertRaises(ValueError):
            limits(ZERO, True)


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        trace, prior = fake()
        cls.arithmetic = numerical(prior)
        cls.timing = dict(profile(trace, prior), launcher_seconds=2111.0)

    def test_report_and_pins(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "fake.json"
            path.write_text(json.dumps(dict(summary=self.timing, receipt="a"*64)))
            pin = sha256(path.read_bytes()).hexdigest()
            text = report(self.arithmetic, load(path, pin))
            self.assertIn("209,715.2 physical", text)
            self.assertIn("419,430.4 positions/s", text)
            path.write_text(path.read_text() + " ")
            with self.assertRaises(ValueError):
                load(path, pin)

    def test_failure_and_bad_sensitivity(self):
        a = deepcopy(self.arithmetic)
        a["passed"] = False
        with self.assertRaises(ValueError):
            report(a, self.timing)
        v = deepcopy(self.timing)
        v["first_two"][0]["metrics"] = False
        v.update(matches_arithmetic=False, usable_for_feasibility=False)
        with self.assertRaises(ValueError):
            report(self.arithmetic, v)
        phases = deepcopy(self.timing["warmup_sections"])
        phases["sensitivity"]["scenarios"]["backward"]["zero"]["saved_fraction"] = .51
        with self.assertRaises(ValueError):
            backward(phases)

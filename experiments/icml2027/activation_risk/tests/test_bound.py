import itertools
import math
import unittest
from decimal import Decimal as D, localcontext

from activation_risk.bound import (
    FAMILY,
    N,
    REFERENCE,
    document_cap,
    minimum_balanced,
    sensitivity,
    upper,
)


class TestSensitivity(unittest.TestCase):
    def test_algebraic_worst_case(self):
        maximum = float(document_cap())
        self.assertAlmostEqual(maximum, 0.08664339757011817, places=15)
        for p, m in itertools.product((1e-140, 0.3, 1.0), (0, 0.5, 1, 1 + 1e-12)):
            for a in (0, m / 2, m):
                new = (1 - m / 2) * p + a / 2
                self.assertLessEqual((math.log(p) - math.log(new)) * 32 / 256, maximum + 1e-14)

    def test_zero_independent_probability(self):
        for n, family in itertools.product((1, 5, 256, 10**6), (1, 3)):
            p = float(upper(0, n, family))
            self.assertAlmostEqual((1 - p) ** n, 0.05 / family, delta=1e-11)

    def test_balanced_boundary(self):
        for family, expected in ((1, 260), (FAMILY, 356)):
            m = minimum_balanced(family)
            self.assertEqual(m, expected)
            self.assertLessEqual(upper(0, m, family) * document_cap(), REFERENCE)
            self.assertGreater(upper(0, m - 4, family) * document_cap(), REFERENCE)

    def test_nonzero_likelihood_ratio(self):
        for k, n in ((1, 2), (1, N), (50, N), (128, N), (251, N), (255, N)):
            for family in (1, FAMILY):
                x = k / n
                p = float(upper(k, n, family))
                probability = (p / x) ** k * ((1 - p) / (1 - x)) ** (n - k)
                self.assertGreater(p, x)
                self.assertAlmostEqual(probability, 0.05 / family, delta=1e-12)

    def test_exact_heterogeneous_panels(self):
        for family in (1, FAMILY):
            n = 6
            limits = [float(upper(k, n, family)) for k in range(n + 1)]
            largest = 0.0
            for rates in itertools.combinations_with_replacement((0, 0.13, 0.6, 0.91, 1), n):
                q = math.fsum(rates) / n
                tail = math.fsum(
                    math.prod(p if b else 1 - p for p, b in zip(rates, bits, strict=True))
                    for bits in itertools.product((0, 1), repeat=n)
                    if limits[sum(bits)] < q
                )
                self.assertLessEqual(tail, 0.05 / family + 1e-14)
                largest = max(largest, tail)
            self.assertGreater(largest, 0)

    def test_saturated_and_union(self):
        self.assertEqual(upper(N, N, FAMILY), 1)
        one = sensitivity(1, 0)
        both = sensitivity(1, 1)
        self.assertEqual(both["union_count_upper"], 2)
        self.assertGreater(
            both["individual"]["event_rate_upper"], one["individual"]["event_rate_upper"]
        )
        self.assertEqual(sensitivity(N, N)["union_count_upper"], N)

    def test_sensitivity_report(self):
        z = sensitivity(0, 0)
        self.assertEqual(z["documents"], N)
        self.assertAlmostEqual(z["individual"]["added_nats_per_token_upper"], 0.001007998558)
        self.assertAlmostEqual(z["simultaneous"]["added_nats_per_token_upper"], 0.001374711527)
        for key, size in (("individual", 1), ("simultaneous", FAMILY)):
            self.assertGreater(D(str(z[key]["event_rate_upper"])), upper(0, N, size))
            self.assertGreater(
                D(str(z[key]["added_nats_per_token_upper"])), upper(0, N, size) * document_cap()
            )

    def test_external_precision(self):
        expected = sensitivity(2, 3)
        with localcontext() as ctx:
            ctx.prec = 4
            self.assertEqual(sensitivity(2, 3), expected)

    def test_reject_invalid_observations(self):
        for bad in (True, -1, 0.5, N + 1, "1", None):
            with self.assertRaises(ValueError):
                sensitivity(bad, 1)
            with self.assertRaises(ValueError):
                sensitivity(0, bad)
        for args in ((1, 0, 1), (2, 1, 1), (0, 1, 0), (0, 1, 1.0)):
            with self.assertRaises(ValueError):
                upper(*args)

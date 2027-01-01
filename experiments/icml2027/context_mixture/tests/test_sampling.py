"""Generated finite alphabets and a lazy sampler. No model or corpus involved."""

from fractions import Fraction
from itertools import product
import unittest

from context_mixture.sampling import HORIZON, SPANS, ancestral, work


class Bits:
    def __init__(self, bit):
        self.bits = [bit]

    def getrandbits(self, n):
        if n != 1:
            raise AssertionError("unexpected bit count")
        return self.bits.pop()


class Sampling(unittest.TestCase):
    def test_conditional_finite_tree(self):
        # Each reader depends on its own context and on all the observed tokens.
        for length in range(1, 9):
            total = Fraction()
            for path in product((0, 1), repeat=length):
                a, b, seq = Fraction(1, 2), Fraction(1, 2), Fraction(1)
                for i, t in enumerate(path):
                    ones = sum(path[:i])
                    p = Fraction(1 + ones, i + 4)
                    q = Fraction(4 + i - ones, i + 5)
                    if not t:
                        p, q = 1 - p, 1 - q
                    seq *= (a * p + b * q) / (a + b)
                    a, b = a * p, b * q
                self.assertEqual(seq, a + b)
                total += seq
            self.assertEqual(total, 1)

    def test_only_one_path_runs(self):
        for span in SPANS:
            prefix = range(span - HORIZON)
            for bit in (0, 1):
                calls = []

                def generate(seen, count, rng):
                    self.assertEqual(seen[-1], prefix[-1])
                    self.assertEqual(rng.bits, [])
                    calls.append(len(seen))
                    return range(count)

                result = ancestral(prefix, generate, Bits(bit))
                self.assertEqual(result, tuple(range(256)))
                self.assertEqual(calls, [len(prefix) if bit else 3840])
            self.assertEqual(work(span)["expected_sampled_prefix"] * 2, len(prefix) + 3840)
            self.assertEqual(work(span)["sampled_output_positions"], 256)
            self.assertEqual(work(span)["dual_output_positions"], 512)

    def test_exclusions(self):
        with self.assertRaises(ValueError):
            ancestral(range(4096), None, Bits(0))
        with self.assertRaises(ValueError):
            ancestral(range(16384 - 256), None, Bits(2))
        for seq in ([0] * 255, [-1] * 256, [True] * 256):
            with self.assertRaises(ValueError):
                ancestral(range(16384 - 256), lambda *args: seq, Bits(1))

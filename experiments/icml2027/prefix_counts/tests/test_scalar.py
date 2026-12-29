"""Invented prefixes and slot weights only."""

from collections import Counter
import math
import random
import struct
import unittest

from prefix_counts.scalar import outside, tilt


class CountTest(unittest.TestCase):
    def test_exclusion_and_extension(self):
        first = [2] * 16 + [3] * 16
        self.assertEqual(outside(first, [0, -1], [2, 3, -1]), ([0, 0, 0], 0))
        prefix = first + [2, 3] * 8 + [2] * 16
        ask = [-1, 2, 3, 2, 8]
        self.assertEqual(outside(prefix, [0, -1], ask), ([0, 8, 24, 8, 0], 32))
        self.assertEqual(outside(prefix, [2, 0], ask), ([0, 0, 16, 0, 0], 16))
        self.assertEqual(outside(prefix, [0, 2], []), ([], 16))
        # The old query becomes external on the next block. An unseen suffix
        # never affects the earlier boundary or leaks into an independent row.
        full = prefix + [3] * 32
        self.assertEqual(outside(full, [0, 2], ask), ([0, 16, 32, 16, 0], 48))
        full[64:] = [8] * 32
        self.assertEqual(outside(full[:64], [0, 2], ask), ([0, 0, 16, 0, 0], 16))
        self.assertEqual(outside([8] * 64, [0, 2], ask), ([0, 0, 0, 0, 16], 16))

    def test_generated_subtraction_reference(self):
        rng = random.Random(128)
        for n in (2, 4, 8, 32, 128):
            for _ in range(8):
                pages = [rng.choices([0, 2, 7, 13, 248069], k=16) for _ in range(n)]
                prefix = sum(pages, [])
                pos = rng.sample(range(n - 1), min(2, n - 1))
                if n == 2 or rng.randrange(2):
                    pos = [pos[0], -1]
                ask = [0, -1, 7, 2, 7, 248069, 1, 13]
                ref = Counter(prefix)
                for i in [*pos, n - 1]:
                    if i >= 0:
                        ref.subtract(pages[i])
                before = prefix.copy(), pos.copy(), ask.copy()
                self.assertEqual(outside(prefix, pos, ask), ([ref[x] for x in ask], ref.total()))
                self.assertEqual((prefix, pos, ask), before)

    def test_counter_range(self):
        ids = [248069] * 524288
        ids[16] = 0
        self.assertEqual(outside(ids, [32766, 0], [0, 248069, -1]), ([1, 524239, 0], 524240))

    def test_invalid(self):
        prefix = [0] * 64
        for pos in ([], [0], [1, 2, 0], [0, 0], [-1, 0], [3, -1], [0, 3], [2, -2], [True, 0]):
            with self.assertRaises(ValueError):
                outside(prefix, pos, [1])
        for values in ([], [1] * 16, [1] * 63, [-1] + prefix[1:], prefix[:-1] + [248070]):
            with self.assertRaises(ValueError):
                outside(values, [0, -1], [])
        for bad in (-2, 248070, True, 1.0):
            with self.assertRaises(ValueError):
                outside(prefix, [2, 0], [bad])


class TiltTest(unittest.TestCase):
    def test_known_odds_and_constants(self):
        w = [0.125, 0.125] + [0.0] * 14 + [0.03125] * 16
        c = [0, 3] + [999] * 14 + [7] * 16
        for t, odds in ((-1, 0.25), (-0.5, 0.5), (0, 1), (0.5, 2), (1, 4)):
            out = tilt(w, c, t)
            self.assertAlmostEqual(out[1] / out[0], odds)
            self.assertAlmostEqual(out[0] + out[1], 0.25)
            self.assertEqual(out[2:], w[2:])
        self.assertEqual(tilt([0.0] * 32, c, 1), [0.0] * 32)

    def test_tiny_mass_and_empty_page(self):
        weights = [1e-308, 1e-308] + [0.0] * 30
        counts = [0, 524240] + [0] * 30
        out = tilt(weights, counts, -1)
        self.assertTrue(out[0] > out[1] > 0)
        self.assertTrue(math.isclose(math.fsum(out), math.fsum(weights), rel_tol=1e-15))
        self.assertEqual(out[2:], weights[2:])

    def test_zero_is_bit_exact_copy(self):
        w = [-0.0, 0.0, 1e-302, 0.123456789012345] * 8
        out = tilt(w, list(range(32)), 0.0)
        self.assertIsNot(out, w)
        self.assertEqual(struct.pack("32d", *out), struct.pack("32d", *w))

    def test_generated_log_domain_reference(self):
        rng = random.Random(18)
        for _ in range(24):
            w = [rng.choice([0.0, rng.random() / 32]) for _ in range(32)]
            c = [rng.choice([0, 0, 5, 524240, rng.randrange(16000)]) for _ in range(32)]
            before = w.copy(), c.copy()
            for t in (0, -0.5, 0.5, -1, 1):
                actual = tilt(w, c, t)
                for s in (slice(16), slice(16, 32)):
                    u = [x * math.exp(t * math.log1p(y)) for x, y in zip(w[s], c[s], strict=True)]
                    mass = math.fsum(w[s])
                    scale = mass / math.fsum(u) if mass else 0
                    self.assertTrue(math.isclose(math.fsum(actual[s]), mass, rel_tol=1e-15))
                    for a, b in zip(actual[s], u, strict=True):
                        self.assertTrue(math.isclose(a, b * scale, rel_tol=1e-14))
                self.assertEqual((w, c), before)

    def test_invalid(self):
        w = [0.0] * 32
        c = [0] * 32
        for bad in (
            w[:-1],
            w + [0.0],
            w[:-1] + [True],
            w[:-1] + [-1.0],
            [math.nan] * 32,
            [math.inf] * 32,
        ):
            with self.assertRaises(ValueError):
                tilt(bad, c, 0)
        for bad in (c[:-1], c + [0], c[:-1] + [-1], [True] * 32, [0.0] * 32):
            with self.assertRaises(ValueError):
                tilt(w, bad, 1)
        for bad in (0.25, -2, True, math.nan, "1"):
            with self.assertRaises(ValueError):
                tilt(w, c, bad)

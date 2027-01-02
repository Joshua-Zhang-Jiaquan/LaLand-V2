"""Generated codebook checks with a scalar exact-rational lag oracle."""

from collections import Counter, defaultdict
from fractions import Fraction
import unittest

import numpy as np
from numpy.testing import assert_array_equal

from prompt_codes.fit import _residual, fit


def scalar(pairs, halves=None):
    """Walk targets and preceding lags directly, using exact Python fractions."""
    counts = Counter(int(w) for words, _ in pairs for w in words)
    slots = np.zeros(248070, np.uint16)
    for i, w in enumerate(sorted(counts, key=lambda w: (-counts[w], w))[:4095], 1):
        slots[w] = i
    table = np.zeros((3, 4096, 64), np.int16)
    bands = (range(1, 2), range(2, 5), range(5, 17))
    for stage, lags in enumerate(bands):
        totals = defaultdict(Fraction)
        sizes = Counter()
        for words, teacher in pairs:
            for t, target in enumerate(teacher):
                prior = [int(slots[words[t-lag]]) for lag in lags if lag <= t]
                sizes.update(prior)
                for k, value in enumerate(target):
                    error = Fraction(float(value))
                    for i, past in enumerate(bands[:stage]):
                        terms = (int(table[i, slots[words[t-j]], k]) for j in past if j <= t)
                        error -= Fraction(sum(terms), 4096*len(past))
                    for slot in prior:
                        totals[slot, k] += error
        for (slot, k), total in totals.items():
            exact = 4096 * total / (sizes[slot] + 8)
            if halves is not None and exact.denominator == 2:
                halves[stage, slot, k] = exact
            q = round(exact)
            table[stage, slot, k] = min(16384, max(-16384, q))
    return slots, table


def data():
    rng = np.random.default_rng(7341)
    pairs = []
    for _ in range(2):
        words = rng.integers(0, 12, 23, dtype=np.uint32)
        words[-1] = 248069
        teacher = rng.integers(-32, 33, (23, 64)).astype(np.float64) / 8.
        words.setflags(write=False)
        teacher.setflags(write=False)
        pairs.append((words, teacher))
    return pairs


def run(pairs):
    return fit(lambda: iter(pairs), documents=len(pairs), length=len(pairs[0][0]))


class Codebook(unittest.TestCase):
    def test_exact_scalar_agreement_and_layout(self):
        # Every source occurs once. The first code is a multiple of 1485.
        # At stage two, each sum of 8*1485 multiples divided by 9, 10 or 11
        # gives a multiple of three, so even the thirds are exact in binary.
        rng = np.random.default_rng(42)
        pairs = []
        for base in (0, 100):
            w = np.arange(base, base + 23, dtype=np.uint32)
            w[-1] = 248069
            t = rng.integers(-1, 2, (23, 64)) * (9*1485/4096.)
            pairs.append((w, t))
        expected = scalar(pairs)
        assert_array_equal(expected[1][1] % 3, 0)
        before = [a.tobytes() for pair in pairs for a in pair]
        actual = run(pairs)
        for a, e in zip(actual, expected, strict=True):
            self.assertEqual((a.shape, a.dtype), (e.shape, e.dtype))
            self.assertTrue(a.flags.c_contiguous)
            self.assertFalse(a.flags.writeable)
            assert_array_equal(a, e)
            with self.assertRaises(ValueError):
                a.flat[0] = 1
        self.assertEqual(before, [a.tobytes() for pair in pairs for a in pair])
        self.assertEqual(actual[0][42], 0)
        assert_array_equal(actual[1][:, 0], 0)
        self.assertTrue(all(stage.any() for stage in actual[1]))

    def test_repeated_ids_and_third_stage_exact_half_ties(self):
        # Reusing a single source with 16 targets fits ±8192, then ±3441.
        # The latter are divisible by three. All residuals are dyadic.
        words = np.repeat(np.uint32(41), 17)
        t = np.tile(3.*(np.arange(64) % 3 - 1), (17, 1))
        exact = [(words, t)]
        assert_array_equal(run(exact)[1], scalar(exact)[1])

        # Reducing with pre-divided thirds used to give +1025 and -33
        # on these exact half ties. The integer-scaled reduction gives
        # +1026 and -32 and matches the scalar oracle across all entries.
        pairs, halves = data(), {}
        _, expected = scalar(pairs, halves)
        _, actual = run(pairs)
        self.assertEqual(halves[2, 11, 19], Fraction(2051, 2))
        self.assertEqual(halves[2, 11, 21], Fraction(-65, 2))
        assert_array_equal(actual[2, 11, [19, 21]], [1026, -32])
        assert_array_equal(actual, expected)

    def test_final_id_counts_ties_tail_slot_and_boundaries(self):
        # Every ID occurs once. The smallest, ID zero, is the final input.
        # The five largest IDs feed one pooled slot despite their distinct targets.
        words = np.arange(4100, dtype=np.uint32)[::-1]
        teacher = np.zeros((len(words), 64))
        teacher[1:6, 0] = [1., 2., 3., 4., -2.]
        slots, table = run([(words, teacher)])
        assert_array_equal(slots[:4095], np.arange(1, 4096))
        assert_array_equal(slots[4095:], 0)
        self.assertEqual(table[0, 0, 0], round(8*4096 / 13))
        assert_array_equal(table[:, slots[0]], 0)

        a = np.arange(17, dtype=np.uint32)
        b = a + 100
        b[-1] = a[9]
        z = np.zeros((17, 64))
        z[0] = 4.
        slots, table = run([(a, z), (b, -z)])
        self.assertEqual(slots[9], 1)
        self.assertEqual((slots[0], slots[1], slots[100]), (2, 3, 18))
        # Neither prompt has an in-bounds source for its first teacher row.
        assert_array_equal(table, 0)

    def test_ties_to_even_and_no_residual_clipping(self):
        words = np.arange(17, dtype=np.uint32)
        t = np.zeros((17, 64))
        t[1, :8] = np.array([.5, 1.5, 2.5, 3.5, -.5, -1.5, -2.5, -3.5]) * 9/4096
        slots, table = run([(words, t)])
        assert_array_equal(table[0, slots[0], :8], [0, 2, 2, 4, 0, -2, -2, -4])

        # Rare source 1 precedes a positive excursion, while its immediate
        # followers usually precede -4, making the next-stage residual >4.
        phase = np.arange(640) % 32
        words = (phase == 0).astype(np.uint32)
        t = np.zeros((len(words), 64))
        t[:, 0] = np.where((2 <= phase) & (phase <= 4), 4., -4.)
        t[:, 1] = -t[:, 0]
        slots, table = run([(words, t)])
        self.assertLess(table[0, slots[0], 0], -3*4096)
        assert_array_equal(table[1, slots[1], :2], [16384, -16384])

    def test_missing_lags_are_zero_and_width_is_fixed(self):
        t = np.full((17, 64), -4.)
        slots = np.zeros(17, np.uint16)
        previous = np.zeros((2, 1, 64), np.int16)
        previous[0] = 4*4096
        previous[1] = 3*4096
        got = _residual(t, slots, previous, np.empty((18, 64)),
                        np.empty((16, 64)), np.empty_like(t))
        assert_array_equal(got[:5, 0], [-12., -24., -27., -30., -33.])
        assert_array_equal(got[5:], -33.)
        assert_array_equal(t, -4.)

    def test_replay_by_content_and_document_order(self):
        pairs = data()
        calls = []

        def fresh():
            calls.append(None)
            return ((w.copy(), np.array(t, order="F")) for w, t in pairs)

        result = fit(fresh, documents=2, length=23)
        self.assertEqual(len(calls), 4)
        for a, b in zip(result, run(pairs), strict=True):
            self.assertEqual(a.tobytes(), b.tobytes())

        w, t = pairs[0]
        new_ids, new_values = w.copy(), t.copy()
        new_ids[-1] = 0
        new_values[0, 63] = np.nextafter(t[0, 63], 0. if t[0, 63] else 1.)
        for changed in ([(new_ids, t), pairs[1]], [(w, new_values), pairs[1]], pairs[::-1]):
            for k in (1, 2, 3):
                streams = iter([pairs] * k + [changed] + [pairs] * (3-k))
                with self.assertRaisesRegex(ValueError, "replay"):
                    fit(lambda: next(streams), documents=2, length=23)

    def test_invalid_sources(self):
        w, t = data()[0]
        for factory in (None, iter([(w, t)]), lambda: None, lambda: [],
                        lambda: [w], lambda: [(w,)], lambda: [(w, t)]*2):
            self.assertRaises(ValueError, fit, factory, documents=1, length=23)
        exhausted = iter([(w, t)])
        self.assertRaises(ValueError, fit, lambda: exhausted, documents=1, length=23)
        for n, length in ((True, 23), (0, 23), (193, 23), (1, 16), (1, 16129), (1, 23.)):
            self.assertRaises(ValueError, fit, lambda: [(w, t)], documents=n, length=length)
        for bad in (w.astype(np.int32), np.ma.array(w), w[:-1], w[:, None],
                    np.full_like(w, 248070)):
            self.assertRaises(ValueError, fit, lambda: [(bad, t)], documents=1, length=23)
        for bad in (t.astype(np.float32), t[:-1], t[:, :-1], np.ma.array(t)):
            self.assertRaises(ValueError, fit, lambda: [(w, bad)], documents=1, length=23)
        for value in (np.inf, -np.inf, np.nan, 4.0000001, -4.0000001):
            bad = t.copy()
            bad[-1, 63] = value
            self.assertRaises(ValueError, fit, lambda: [(w, bad)], documents=1, length=23)

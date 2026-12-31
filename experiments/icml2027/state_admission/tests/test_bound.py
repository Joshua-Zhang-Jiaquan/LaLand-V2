from fractions import Fraction as F
from itertools import combinations
from math import ceil
import unittest

from state_admission import SLACK, STOPS, bound, costs, optimum, rate_floor, replay
from stage_outlook import TRIALS, window


def exhaustive(table):
    # Interleave two distinct students in every order preserving both local chains.
    n = len(table)
    out = []
    for left in combinations(range(n * 2), n):
        i = j = 0
        total = F(0)
        peak = F(0)
        for k in range(n * 2):
            if k in left:
                cost, hold = table[i]
                i += 1
            else:
                cost, hold = table[j]
                j += 1
            peak = max(peak, total + hold + SLACK)
            total += cost
        out.append(peak)
    assert len(out) == 70
    return min(out)


class AdmissionTests(unittest.TestCase):
    def test_best_order_independent(self):
        for r in (30000, 57119, 187653, 680000, 12000000):
            t = costs(r)
            self.assertEqual(exhaustive(t), bound(2, r)["peak"])
        t = tuple((F(i + 1), F(2 * i + 2)) for i in range(4))
        self.assertEqual(exhaustive(t), optimum(2, t)[0])

    def test_n_states_and_qualifications(self):
        for w, count in ((2, 15), (4, 70)):
            d = bound(w, 60427)
            self.assertEqual(d["states"], count)
            self.assertGreater(d["peak"], F(401, 10))
            for j in range(w):
                self.assertEqual(tuple(s for i, s, _ in d["trace"] if i == j), STOPS)

    def test_minute_windows(self):
        for r in (30715, 60001, 400000):
            for (_, h), stop in zip(costs(r), STOPS, strict=True):
                self.assertEqual(h * 60 / 8, window(TRIALS[stop], r)[0])

    def test_threshold_replay(self):
        for workers in (2, 4):
            for room in (42.9, 73.123, 157.384, 500.0):
                rate = rate_floor(workers, room)
                self.assertLessEqual(bound(workers, rate)["peak"], F(str(room)))
                prior = bound(workers, rate - 1)
                self.assertTrue(prior is None or prior["peak"] > F(str(room)))

    def test_last_qualification_not_affordable(self):
        for room in (-3, 0, 40, 40.1):
            self.assertIsNone(rate_floor(4, room))

    def test_uninterrupted_fixed_window(self):
        minimum = ceil(120 * 16 * 262144 / (300 * 60))
        self.assertIsNone(costs(minimum - 1))
        self.assertIsNotNone(costs(minimum))
        self.assertEqual(rate_floor(2, 10000), minimum)

    def test_rate_not_average(self):
        # An average-only calculation omits the last 262K booking.
        self.assertGreater(rate_floor(4, 85), ceil(4 * 8 * 2**31 / (3600 * 85)))

    def test_monotonic(self):
        for w in (2, 4):
            samples = [bound(w, r)["peak"] for r in range(30000, 500000, 6461)]
            self.assertEqual(samples, sorted(samples, reverse=True))

    def test_paused_interval_breaks_the_one_booking_premise(self):
        rate = 25000
        self.assertIsNone(costs(rate))
        half = F(60 * 16 * 262144, 60 * rate)
        self.assertLess(half, 300)
        self.assertGreater(2 * half, 300)

    def test_bad_inputs(self):
        for n in (False, 1, 3, 8, 2.0):
            with self.assertRaises(ValueError):
                rate_floor(n, 90)
        for r in (True, 0, -1, 2.5):
            with self.assertRaises(ValueError):
                costs(r)
        for room in (True, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                rate_floor(4, room)
        with self.assertRaises(ValueError):
            replay(2, costs(90000), (0, 0, 1, 1, 3, 3, 2, 2))
        with self.assertRaises(ValueError):
            optimum(2, ((F(3), F(2)),) * 4)

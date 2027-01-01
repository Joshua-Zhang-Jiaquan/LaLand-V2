"""Generated 2×2 families and an independent probability-space calculation."""

from itertools import permutations
from math import exp, isfinite, log, prod
from unittest import TestCase

from answer_assignment.additive import _transform, measure


LABELS = (9, 2, 5, 6)


def normalize(weights):
    return [[x / sum(row) for x in row] for row in weights]


class Additive(TestCase):
    def test_exact_addition_can_have_zero_interaction(self):
        # -(d-x-y)^2 = -d^2 + 2dx + 2dy - (x+y)^2. The mixed term is
        # constant across digits, so even an exact sum argmax can survive.
        sums = tuple(x + y for x in (1, 5) for y in (0, 2))
        prob = normalize([[exp(-(d - s)**2) for d in range(10)] for s in sums])
        result = measure([list(map(log, r)) for r in prob], sums)
        for prefix in ("live_", "projected_", "held_"):
            self.assertLess(result[prefix + "kl"], 1e-26)
            for key in ("digit_credit", "assignment_credit"):
                self.assertEqual(result[prefix + key], 1.0)
            for key in ("digit_nll", "assignment_nll"):
                self.assertAlmostEqual(result[prefix + key], result["live_" + key])

    def test_one_cell_never_enters_its_held_prediction(self):
        t = [[0] * 10 for _ in range(4)]
        for i in range(4):
            t[i][5] = -12
            projected, held = _transform(t)
            self.assertEqual(held[i], (0,) * 10)
            self.assertEqual(projected[i][5], -9)
            self.assertEqual(held[i ^ 3][5], 12)
            for j in (i ^ 1, i ^ 2):
                self.assertEqual(held[j][5], -12)
            for j in range(4):
                self.assertEqual(held[j][5], 4 * projected[j][5] - 3 * t[j][5])
            t[i][5] = 0

    def test_direct_probability_reference(self):
        w = [[(i * i + 3 + d * (i + 1))**2 + 1 for d in range(10)] for i in range(4)]
        p = normalize(w)
        r = measure([list(map(log, row)) for row in p], LABELS)
        held = [[w[i ^ 1][d] * w[i ^ 2][d] / w[i ^ 3][d] for d in range(10)] for i in range(4)]
        proj = [[(v**3 * h)**.25 for v, h in zip(row, other)] for row, other in zip(w, held)]
        self.assertEqual(len(r), 15)
        for path, q in (("live_", p), ("projected_", normalize(proj)), ("held_", normalize(held))):
            kl = sum(v * log(v / x) for a, b in zip(p, q) for v, x in zip(a, b)) / 4
            self.assertAlmostEqual(r[path + "kl"], kl, places=13)
            self.assertAlmostEqual(r[path + "digit_nll"], -sum(log(a[j]) for a, j in zip(q, LABELS)) / 4)
            mass = [prod(a[j] for a, j in zip(q, order)) for order in permutations(LABELS)]
            self.assertAlmostEqual(r[path + "assignment_nll"], log(sum(mass) / mass[0]))
            self.assertEqual(r[path + "assignment_credit"], (mass[0] == max(mass)) / mass.count(max(mass)))
        self.assertGreater(r["projected_kl"], 0)

    def test_row_offsets_underflow_and_ties(self):
        t = [[-10000 * abs(i - j) for j in range(10)] for i in range(4)]
        shifted = [[x + offset for x in row] for row, offset in zip(t, (77, 42, -57, -997))]
        r = measure(t, LABELS)
        self.assertTrue(all(isfinite(x) for x in r.values()))
        self.assertEqual(r, measure(shifted, LABELS))
        scores = measure([[-1e20] * 10] * 4, LABELS)
        for path in ("live_", "projected_", "held_"):
            self.assertEqual(scores[path + "digit_credit"], .1)
            self.assertAlmostEqual(scores[path + "digit_nll"], log(10))
            self.assertEqual(scores[path + "assignment_credit"], 1 / 24)
            self.assertAlmostEqual(scores[path + "assignment_nll"], log(24))
            self.assertEqual(scores[path + "kl"], 0)

    def test_fail_closed(self):
        row = [-10.] * 10
        for t in (None, row, [row] * 3, [row] * 3 + [row[:9]]):
            with self.assertRaises(ValueError):
                measure(t, LABELS)
        for v in (True, None, "-1", float("inf"), float("nan"), float("-inf"), -10**500):
            with self.assertRaises(ValueError):
                measure([row] * 3 + [row[:9] + [v]], LABELS)
        for y in ([1, 2, 3, 4], (0, 1, True, 2), (0, 1, 2, 2), (1, 2, 3, 10), (1, 2, 3), (-1, 2, 3, 4)):
            with self.assertRaises(ValueError):
                measure([row] * 4, y)

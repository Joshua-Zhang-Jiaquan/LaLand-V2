"""Generated 2×2 prompt families, independent of model and archive dependencies."""

from itertools import permutations
from math import exp, isfinite, log, log1p, prod
from unittest import TestCase

from answer_assignment.parts import measure


class Assignment(TestCase):
    def test_all_and_partial_ties(self):
        r = measure([[-7] * 4] * 4)
        self.assertAlmostEqual(r["assignment_nll"], log(24))
        self.assertEqual(r["assignment_credit"], 1 / 24)
        for axis in ("x", "y"):
            self.assertEqual(r[axis + "_margin"], 0)
            self.assertEqual(r[axis + "_credit"], 0.5)
            self.assertEqual(r[axis + "_gap"], 0)
            self.assertAlmostEqual(r[axis + "_centered_nll"], log(2))
        t = [[-1, -1, -9, -9], [-1, -1, -9, -9], [-9, -9, -1, -9], [-9, -9, -9, -1]]
        self.assertEqual(measure(t)["assignment_credit"], 0.5)
        self.assertEqual(measure(t[::-1])["assignment_credit"], 0.0)

    def test_assignment_can_succeed_with_wrong_free_answers(self):
        # An unlisted token with probability 0.8 beats every offered answer.
        w = [
            [(4 if i == j else 1) * (5 if j == 0 else 1) / 128 for j in range(4)]
            for i in range(4)
        ]
        self.assertTrue(all(sum(row) + 0.8 <= 1 and max(row) < 0.8 for row in w))
        self.assertTrue(all(row.index(max(row)) == 0 for row in w))
        t = [tuple(map(log, row)) for row in w]
        r = measure(t)
        masses = [
            prod(row[j] for row, j in zip(w, order)) for order in permutations(range(4))
        ]
        self.assertEqual(r["assignment_credit"], 1.0)
        self.assertAlmostEqual(r["assignment_nll"], log(sum(masses) / masses[0]))
        self.assertAlmostEqual(r["assignment_nll"], log(393 / 256))
        for axis in ("x", "y"):
            self.assertAlmostEqual(r[axis + "_margin"], log(4))
            self.assertAlmostEqual(r[axis + "_centered_nll"], log(1.25))
            self.assertGreater(r[axis + "_gap"], 0)

    def test_axis_pairing_and_shift_invariance(self):
        t = ((-2, -3, -8, -10), (-3, -4, -10, -2), (-2, -12, -3, -3), (-6, -11, -3, -9))
        r = measure(t)
        for ax, ds, credit in (
            ("x", (6, -1, -2, 2), 0.75),
            ("y", (1, -1, 0, -6), 0.25),
        ):
            b = sum(log1p(exp(-x)) for x in ds) / 4
            c = sum(log1p(exp(-(x + y) / 2)) for x, y in (ds[:2], ds[2:])) / 2
            for k, value in (
                ("margin", sum(ds) / 4),
                ("binary_nll", b),
                ("centered_nll", c),
                ("gap", b - c),
                ("credit", credit),
            ):
                self.assertAlmostEqual(r[ax + "_" + k], value)
        shifted = [[x + i * 1000 for x in row] for i, row in enumerate(t)]
        self.assertEqual(measure(shifted), r)
        moved = measure([[x - j * 2000 for j, x in enumerate(row)] for row in shifted])
        for key, value in r.items():
            if key.endswith(("binary_nll", "gap")):
                self.assertNotEqual(moved[key], value)
            else:
                self.assertEqual(moved[key], value)

    def test_extreme_and_nearly_equal_logits(self):
        t = [[-1 if i == j else -1e30 for j in range(4)] for i in range(4)]
        for table in (t, t[::-1]):
            self.assertTrue(all(map(isfinite, measure(table).values())))
        self.assertEqual(measure(t)["assignment_nll"], 0.0)
        self.assertEqual(measure(t[::-1])["assignment_nll"], 4e30)
        # Swapping the first two columns gains exactly one nat. Subtracting
        # already rounded margins would lose this distinction.
        t[0][:2], t[1][:2] = [-1e20, -2], [-1e20, -3]
        r = measure(t)
        self.assertAlmostEqual(r["assignment_nll"], log1p(exp(1)))
        self.assertEqual(r["assignment_credit"], 0)
        self.assertEqual(r["y_credit"], 0.5)
        q = 1e-10
        r = measure([[q, 0, q, 0]] * 4)
        self.assertEqual(r["x_gap"], 0.0)
        self.assertAlmostEqual(r["y_gap"] / q**2, 1 / 8)

    def test_invalid_table(self):
        row = [0] * 4
        for bad in (None, [], row, [row] * 5, [row] * 3 + [row[:3]]):
            with self.assertRaises(ValueError):
                measure(bad)
        for bad in (
            True,
            False,
            None,
            "0",
            1e100,
            -(10**400),
            float("nan"),
            float("-inf"),
        ):
            with self.assertRaises(ValueError):
                measure([row] * 3 + [[0, 0, 0, bad]])

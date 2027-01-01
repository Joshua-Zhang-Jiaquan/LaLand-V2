"""Counterexamples for the assignment aggregate checks."""

from unittest import TestCase
from answer_assignment.parts import measure
from answer_assignment.report import METRICS, check_mode, summary_pair


class Aggregate(TestCase):
    def setUp(self):
        self.equal = measure([[-4.0] * 4 for _ in range(4)])
        self.low = measure(
            [[-2.0 if i == j else -4.0 for j in range(4)] for i in range(4)]
        )
        self.ref = {"x_margin": 0, "y_margin": 0}

    def test_modes(self):
        check_mode(self.equal, self.ref)
        check_mode(self.low, {"x_margin": 2, "y_margin": 2})

    def test_wrong_column_or_broken_jensen_identity(self):
        for k, v in (
            ("x_margin", 1.0),
            ("y_centered_nll", 0.001),
            ("x_gap", 0.1),
            ("assignment_nll", 0),
            ("assignment_credit", float("nan")),
            ("y_credit", True),
        ):
            with self.subTest(key=k), self.assertRaises(ValueError):
                check_mode(dict(self.equal, **{k: v}), self.ref)

    def test_credit_and_nll_have_opposite_signs(self):
        diffs = {
            k: [(self.equal[k] - self.low[k]) * (1 if k.endswith("nll") else -1), -1, 1]
            for k in METRICS
        }
        summary_pair(diffs, self.low, self.equal)
        for k in ("x_gap", "y_binary_nll", "assignment_credit"):
            broken = {**diffs, k: [v for v in diffs[k]]}
            broken[k][0] += 1
            with self.subTest(key=k), self.assertRaises(ValueError):
                summary_pair(broken, self.low, self.equal)

    def test_bad_intervals(self):
        zeros = {k: [0, 0, 0] for k in METRICS}
        summary_pair(zeros, self.equal, self.equal)
        for entry in ([0, 0, -0.1], [0, 0, 1.1], [0, -0.1], [0, 0, float("nan")]):
            with self.assertRaises(ValueError):
                summary_pair(dict(zeros, x_credit=entry), self.equal, self.equal)

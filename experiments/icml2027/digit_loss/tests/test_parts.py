"""Generated families only. All probabilities concern the first prediction."""

from copy import deepcopy
from math import isfinite, log
from unittest import TestCase

from digit_loss.parts import measure

DIGITS = (99, 5, 6, 10, 11, 12, 13, 14, 15, 0)
LABELS = tuple((v, 13, 14) for v in DIGITS[:4])


def records(logs, leading=None):
    return [
        dict(
            generated=[y[0] if leading is None else leading, *y[1:]],
            digits=list(logs),
            pages=[2, 5],
        )
        for y in LABELS
    ]


class Parts(TestCase):
    def test_first_miss_stops_at_the_first_wrong_output(self):
        rows = records([log(0.05)] * 10)
        for wrong in (DIGITS[9], 71):
            rows[0]["generated"] = [wrong] * 3
            rows[1]["generated"][1:] = [wrong, wrong]
            rows[2]["generated"][2] = wrong
            result = measure(LABELS, rows, DIGITS)
            self.assertEqual(result["exact"], 1)
            for i in (1, 2, 3):
                self.assertEqual(result[f"wrong_{i}"], 1)
                self.assertEqual(result[f"wrong_digit_{i}"], int(wrong in DIGITS))
                self.assertEqual(result[f"non_digit_{i}"], int(wrong not in DIGITS))
            self.assertAlmostEqual(result["digit_choice"], 0.4)
            self.assertEqual(result["choice"], 1.0)

    def test_direct_probability_decomposition(self):
        probs = [0.20, 0.11, 0.09, 0.08] + [0.03] * 6
        rows = records(list(map(log, probs)), DIGITS[0])
        result = measure(LABELS, rows, DIGITS)
        self.assertEqual((result["exact"], result["wrong_1"]), (1, 3))
        self.assertEqual((result["digit_choice"], result["choice"]), (1, 1))
        self.assertAlmostEqual(result["digit_nll"], -log(0.66))
        self.assertAlmostEqual(result["family_nll"], -log(0.48 / 0.66))
        self.assertAlmostEqual(
            result["correct_nll"], -sum(log(v / 0.48) for v in probs[:4]) / 4
        )
        self.assertAlmostEqual(result["first_nll"], -sum(map(log, probs[:4])) / 4)

    def test_hidden_max_and_family_ties(self):
        rows = records([-4, -4, -6, -5, -3, -3, -6, -7, -7, -7], DIGITS[4])
        result = measure(LABELS, rows, DIGITS)
        self.assertEqual(result["digit_choice"], 0.0)
        self.assertEqual(result["choice"], 1.0)
        self.assertEqual(result["wrong_digit_1"], 4)

    def test_underflow_and_rounding(self):
        for scale in (10000, 1e300):
            rows = records([-scale] * 10, 8)
            for row in rows:
                row["pages"] = [-1, -1]
            result = measure(LABELS, rows, DIGITS)
            self.assertTrue(all(isfinite(v) for v in result.values()))
            self.assertAlmostEqual(result["family_nll"], log(10 / 4))
            self.assertAlmostEqual(result["correct_nll"], log(4))
            self.assertEqual(result["first_nll"], scale)
        rows = records([-10000.0] * 4 + [-2.0] * 6, DIGITS[4])
        result = measure(LABELS, rows, DIGITS)
        self.assertAlmostEqual(result["family_nll"], 9998 + log(6 / 4))
        rows = records([log(0.1000001)] * 10, DIGITS[0])
        result = measure(LABELS, rows, DIGITS)
        self.assertLess(result["digit_nll"], 0)
        self.assertAlmostEqual(
            result["first_nll"],
            sum(result[k] for k in ("digit_nll", "family_nll", "correct_nll")),
        )

    def test_reject_invalid_or_inconsistent(self):
        good = records([-4.0] * 10)
        for key, value in (
            ("extra", []),
            ("pages", [1, 1]),
            ("pages", [1, -1]),
            ("pages", [-1, -1]),
            ("pages", [1, 32765]),
            ("pages", [True, 1]),
            ("generated", [0, 0]),
            ("generated", [1, 1, 248070]),
            ("generated", [0, False, 0]),
            ("digits", [-2.0] * 10),
            ("digits", [-10000.0] * 10),
            ("digits", [-4.0, -3.0] + [-6.0] * 8),
            ("digits", [-5.0] * 9),
            *(
                ("digits", [bad] + [-4.0] * 9)
                for bad in (True, float("nan"), float("-inf"), 0.1)
            ),
        ):
            rows = deepcopy(good)
            rows[0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                measure(LABELS, rows, DIGITS)
        for args in (
            (LABELS, good[:3], DIGITS),
            (LABELS[:1] * 4, good, DIGITS),
            (LABELS, good, DIGITS[:1] * 10),
            (LABELS, good, DIGITS[:-1] + (True,)),
        ):
            with self.assertRaises(ValueError):
                measure(*args)
        with self.assertRaises(ValueError):
            measure(LABELS, records([log(0.095)] * 10, 8), DIGITS)

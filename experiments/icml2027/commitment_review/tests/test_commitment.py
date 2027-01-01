import unittest
from fractions import Fraction
from commitment_review.replay import EXTRA, JANUARY, JANUARY_WINDOW, audit, cumulative


class Reservations(unittest.TestCase):
    def test_new_day(self):
        self.assertEqual(
            audit(JANUARY, JANUARY_WINDOW, "2027-01-01"),
            (40, {40: 187}, Fraction(17, 90)),
        )
        self.assertEqual(cumulative(), (48, {40: 574, 48: 1281}, Fraction(151, 45)))
        with self.assertRaises(ValueError):
            audit(JANUARY, ("01:10:28", "01:22:46"), "2027-01-01")

    def test_from_per_second_counts(self):
        def elapsed(s):
            h, m, n = map(int, s.split(":"))
            return h * 3600 + m * 60 + n

        n = [0] * 86400
        for _, start, finish, *_ in EXTRA:
            for t in range(elapsed(start), elapsed(finish)):
                n[t] += 1
        self.assertEqual(
            audit(), (48, {40: n.count(1), 48: n.count(2)}, Fraction(19, 6))
        )
        self.assertEqual((sum(n), n.count(1), n.count(2), max(n)), (2949, 387, 1281, 2))

    def test_disjoint(self):
        self.assertEqual(
            audit(
                (
                    ("A", "12:00:00", "12:00:30", 10, "failed"),
                    ("B", "12:00:30", "12:01:30", 35, "succeeded"),
                )
            ),
            (40, {40: 90}, Fraction(1, 10)),
        )

    def test_bad_evidence(self):
        for wrong in (
            (),
            (EXTRA[0],) * 2,
            (("C", "12:00:00", "12:01:00", 61, "failed"),),
            (("C", "12:00:00", "12:01:00", 1, "running"),),
            (("C", "12:00:00", "12:01:00", True, "failed"),),
            (("C", "08:00:00", "12:01:00", 20, "succeeded"),),
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                audit(wrong)

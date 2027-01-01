"""Independent checks on aggregate arithmetic only."""

from copy import deepcopy
from unittest import TestCase

from digit_loss import report as r


def row():
    return dict(
        prompts=80,
        exact=4,
        first=60,
        wrong_1=20,
        wrong_2=40,
        wrong_3=16,
        wrong_digit_1=18,
        non_digit_1=2,
        wrong_digit_2=39,
        non_digit_2=1,
        wrong_digit_3=16,
        non_digit_3=0,
        choice=68.5,
        digit_choice=60.5,
        first_nll=0.5,
        digit_nll=0.05,
        family_nll=0.25,
        correct_nll=0.20,
    )


class Check(TestCase):
    def test_first_error(self):
        a = row()
        r.verify_row(a, 80, a)
        for key in a:
            v = deepcopy(a)
            v[key] = v[key] + 1
            if key == "digit_choice":
                v[key] = 80
            with self.subTest(field=key), self.assertRaises(ValueError):
                r.verify_row(v, 80, a)

    def test_digits_are_conditional(self):
        a = row()
        a["family_nll"] = 0.55
        a["correct_nll"] = -0.10
        with self.assertRaises(ValueError):
            r.verify_row(a, 80, a)
        a.update(family_nll=0.25, digit_nll=-1e-6, correct_nll=0.250001)
        r.verify_row(a, 80, a)

    def test_gain_sign(self):
        a = {k: v * 2 if k in r.COUNT else v for k, v in row().items()}
        b = dict(a, first=100, exact=6, first_nll=0.55, correct_nll=0.25)
        t = {k: [0.0, 0.0, 0.0] for k in r.LOSS}
        t.update(
            first=[0.125, 0.01, 0.25],
            exact=[0.0125, -0.01, 0.025],
            correct_nll=[0.05, -0.01, 0.2],
            first_nll=[0.05, 0.03, 0.15],
        )
        r.contrast(t, a, b)
        with self.assertRaises(ValueError):
            r.contrast(t, b, a)
        for k in ("first", "exact", "first_nll"):
            bad = deepcopy(t)
            bad[k][1] = float("nan")
            with self.assertRaises(ValueError):
                r.contrast(bad, a, b)

    def test_protocol(self):
        with self.assertRaises(ValueError):
            r.audit(dict())

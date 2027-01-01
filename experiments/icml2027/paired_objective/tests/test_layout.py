"""Generated metadata and IDs. No task templates, reader or storage access."""

from array import array
from unittest import TestCase

from paired_objective.layout import verify


def generate(width):
    q = width - 32
    p1, p2 = 32, 1040
    group = [array("I", [0]) * width for _ in range(4)]
    for j, row in enumerate(group):
        row[p1] = 1 + j // 2
        row[p2] = 3 + j % 2
        row[q] = 10 + j
    args = dict(
        positions=(p1, p2), prediction=q, gap=262144, owners=(7, 1, 2, 3), vocabulary=32
    )
    return group, args


class LayoutTest(TestCase):
    def test_long_and_causal(self):
        rows, a = generate(524288)
        rec = verify(rows, **a)
        self.assertEqual(rec.choices, (10, 11, 12, 13))
        self.assertGreater(min(rec.first_gap, rec.second_gap), 262144)
        rows[0][-1] = 30
        self.assertEqual(verify(rows, **a), rec)
        rows[3][a["prediction"] - 1] = 30
        with self.assertRaises(ValueError):
            verify(rows, **a)

    def test_bad_controls(self):
        rows, a = generate(16384)
        with self.assertRaises(ValueError):
            verify(rows, **a)
        a.update(gap=8000)
        prior = verify(rows, **a)
        for changes in (
            dict(gap=prior.second_gap),
            dict(positions=(32, True)),
            dict(owners=(0, 2, 2, 3)),
            dict(gap=-1),
            dict(vocabulary=12),
            dict(prediction=False),
            dict(positions=(32, 32)),
            dict(positions=(1040, 32)),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                verify(rows, **{**a, **changes})

    def test_hidden_leaks(self):
        for pos, value in [
            (32, 3),
            (199, 31),
            (16384 - 32, 12),
            (1040, 1),
            (16384 - 1, 32),
        ]:
            rows, a = generate(16384)
            a.update(gap=8192)
            rows[3][pos] = value
            with self.subTest(pos=pos), self.assertRaises(ValueError):
                verify(rows, **a)

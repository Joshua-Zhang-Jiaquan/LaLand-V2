"""Generated rational-probability checks. Run with python -BS and no model imports."""

from fractions import Fraction as F
from itertools import product
from math import exp, fsum, log
from unittest import TestCase

from copy_path.reference import losses


MODES = ("keyed", "scalar", "fixed")


def score(labels, rows, mode, probabilities=None):
    n = len(labels)
    base = probabilities if probabilities is not None else [F(1, 4)] * n
    result = losses(
        tuple(labels) + (0,) * (256 - n),
        [-log(p) for p in base] + [1.0] * (256 - n),
        list(rows) + [()] * (256 - n),
        mode,
    )
    assert len(result) == 256 and all(type(x) is float for x in result)
    return result[:n]


def direct(labels, rows, mode, base):
    # Normalize the child state and the outer probabilities at every step.
    start, persistence = F(1, 32), F(15, 16)
    z, weight = {}, F(1, 2)
    for y, row, prob in zip(labels, rows, base, strict=True):
        chosen = [(p, t) for p, t, n in row if n == max(k[-1] for k in row)]
        shares = {}
        for p, x in chosen:
            credit = dict(
                fixed=F(0),
                keyed=z.get(p - 1, F(0)),
                scalar=sum(z.values(), F(0)) / len(chosen),
            )[mode]
            shares[p] = start / len(chosen) + (persistence - start) * credit
        matches = {p: shares[p] for p, x in chosen if x == y}
        likelihood = prob * (1 - sum(shares.values())) + sum(matches.values())
        total = weight * likelihood + (1 - weight) * prob
        weight = weight * likelihood / total
        z = {p: mass / likelihood for p, mass in matches.items()}
        yield -log(total)


class Reference(TestCase):
    def test_ties_nonwinners_and_position_identity(self):
        rows = [
            ((140, 1, 7), (120, 0, 5), (110, 1, 7), (60, 0, 7)),
            ((141, 0, 8), (111, 1, 8), (61, 1, 4), (41, 0, 4)),
            ((142, 0, 9), (90, 0, 9)),
            ((143, 1, 10), (91, 1, 10)),
            ((144, 0, 4),),
            (),
            ((146, 1, 9),),
        ]
        labels = [1, 0, 0, 0, 0, 1, 1]
        base = [F(1, 8), F(1, 2), F(1, 4), F(1, 20), F(1, 7), F(1, 3), F(1, 2)]
        for mode in MODES:
            values = score(labels, rows, mode, base)
            for x, y in zip(values, direct(labels, rows, mode, base), strict=True):
                self.assertAlmostEqual(x, y, places=13)
            self.assertAlmostEqual(exp(-values[0]), 63 / 64 / 8 + 2 / 3 / 64)

    def test_abstention_mismatch_and_block_boundary(self):
        rows = [()] * 31 + [((80, 1, 4),), ((81, 1, 5),)]
        labels = [0] * 31 + [1, 1]
        keyed = score(labels, rows, "keyed")
        fixed = score(labels, rows, "fixed")
        self.assertLess(keyed[32], fixed[32])
        rows[-1] = ((80, 1, 4),)
        self.assertEqual(score(labels, rows, "keyed"), fixed)
        self.assertEqual(score(labels, rows, "scalar"), keyed)
        # A mismatch or empty row must clear all position credit.
        for second, successor in ((((81, 0, 5),), 82), ((), 81)):
            trial = [rows[31], second, ((successor, 1, 4),)]
            observed = [1, 1, 1]
            for mode in MODES:
                got = score(observed, trial, mode)
                shifted = [*trial[:2], ((109, 1, 4),)]
                self.assertEqual(got, score(observed, shifted, mode))
                reference = direct(observed, trial, mode, [F(1, 4)] * 3)
                for x, y in zip(got, reference, strict=True):
                    self.assertAlmostEqual(x, y, places=13)

    def test_normalization_and_no_lookahead(self):
        for mode in MODES:
            total = []
            prefixes = {}
            for seq in product((0, 1), repeat=4):
                rows = [((50 + i, i % 2, 7), (21 + i, 0, 7)) for i in range(4)]
                base = [F(1 + sum(seq[:i]), 2 + i) for i in range(4)]
                probabilities = [p if y else 1 - p for y, p in zip(seq, base)]
                observed = score(seq, rows, mode, probabilities)
                for i in range(1, 5):
                    self.assertEqual(
                        prefixes.setdefault(seq[:i], observed[:i]), observed[:i]
                    )
                    self.assertLessEqual(
                        fsum(observed[:i]) + fsum(map(log, probabilities[:i])),
                        log(2) + 1e-13,
                    )
                total.append(exp(-fsum(observed)))
            self.assertAlmostEqual(fsum(total), 1.0, places=14)

    def test_underflow_and_every_prefix(self):
        rows = [((100 + i, 1, 16),) for i in range(256)]
        for mode in MODES:
            got = losses((0,) * 256, [10000.0] * 256, rows, mode)
            self.assertTrue(all(10000 <= v <= 10001 for v in got))
            for i in range(1, 257):
                self.assertAlmostEqual(
                    fsum(got[:i]) - 10000 * i, log(2 / (1 + (31 / 32) ** i)), places=8
                )
            self.assertEqual(losses((1,) * 256, [0.0] * 256, rows, mode), [0.0] * 256)

    def test_invalid_rows_and_inputs(self):
        x, y, rows = (1,) * 256, [0.5] * 256, [()] * 256
        for bad in (
            ((10, 2, 3),),
            ((10, 2, 11),),
            ((40, 0, 17),),
            ((524032, 0, 4),),
            ((13, 2, 8), (13, 1, 4)),
            ((12, 0, 5), (15, 1, 4)),
            ((45, -1, 4),),
            tuple((n, 0, 4) for n in range(10, 5, -1)),
            ((10, True, 7),),
        ):
            with self.assertRaises(ValueError):
                losses(x, y, [bad] + rows[1:], "keyed")
        for bad in (float("inf"), float("nan"), -0.1, True):
            with self.assertRaises(ValueError):
                losses(x, [bad] + y[1:], rows, "scalar")
        for bad in (
            (x[:-1], y, rows),
            (x, y[:-1], rows),
            (x, y, rows[:-1]),
            ((False,) + x[1:], y, rows),
        ):
            with self.assertRaises(ValueError):
                losses(*bad, "fixed")
        with self.assertRaises(ValueError):
            losses(x, y, rows, "unknown")

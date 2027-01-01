"""Small exhaustive comparisons using rational exponentials and arbitrary exclusions."""

from fractions import Fraction as F
from itertools import combinations, permutations, product
from pathlib import Path
from random import Random
from unittest import TestCase

from read_envelope import count, envelope, signs, weights
from read_envelope.__main__ import render


def brute(rows, k):
    d = len(rows[0]) // 2
    best = [F()] * len(rows)
    for p, m in permutations(range(d), 2):
        mass = [row[p] + row[m + d] for row in rows]
        for dropped in combinations(range(len(rows)), k):
            keep = set(range(len(rows))) - set(dropped)
            denominator = sum(mass[j] for j in keep)
            for i in keep:
                best[i] = max(best[i], F(mass[i], denominator))
    return tuple(best)


class Bounds(TestCase):
    def test_sharp_for_unconstrained_pair(self):
        bank = [signs([100, 1, 1])] + [signs([1, 1, 1])] * 8
        self.assertEqual(envelope(bank, paired=False)[0], F(25, 93))
        target = F(2525, 11637)
        self.assertEqual(envelope(bank)[0], target)
        sequence = [weights(bank, [q, F(1, q), 1])[0] for q in (1, 10, 100, 10**9)]
        self.assertTrue(all(x < y for x, y in zip(sequence, sequence[1:] + [target])))
        self.assertLess(target - sequence[-1], F(1, 10**8))

    def test_no_diagonal_needed(self):
        rng = Random(42)
        for d in (2, 3, 4, 7):
            z = [F(rng.randint(1, 19), rng.randint(1, 19)) for _ in range(d)]
            page = [F(rng.randint(1, 20)) for _ in range(2 * d)]
            direct = sum(x * y for x, y in zip(signs(z), page, strict=True))
            scale = sum(z) * sum(1 / x for x in z)
            other = sum(
                (z[i] / z[j] + F(1, d - 1)) * (page[i] + page[d + j])
                for i, j in permutations(range(d), 2)
            )
            self.assertEqual(scale * direct, other)

    def test_all_exclusions(self):
        rng = Random(42)
        for n, d in ((1, 2), (4, 3), (7, 4)):
            rows = [tuple(rng.randint(1, 5) for _ in range(2 * d)) for _ in range(n)]
            for k in range(n):
                bound = envelope(rows, k)
                self.assertEqual(bound, brute(rows, k))
                simple = envelope(rows, k, paired=False)
                self.assertTrue(
                    all(x <= y <= 1 for x, y in zip(bound, simple, strict=True))
                )
                for removed in combinations(range(n), k):
                    sample = weights(rows, range(1, d + 1), removed)
                    self.assertEqual(sum(sample), 1)
                    for i, (x, y) in enumerate(zip(sample, bound, strict=True)):
                        self.assertLessEqual(x, y)
                        self.assertEqual(i in removed, x == 0)

    def test_queries_and_heads(self):
        for d in (2, 3):
            bank = [signs(z) for z in product((1, 2, 4), repeat=d)]
            for k in (0, 1, 2):
                maxima = envelope(bank, k)
                for z in product((1, 3), repeat=d):
                    for removed in combinations(range(4), k):
                        observed = weights(bank, z, removed)
                        self.assertTrue(
                            all(x <= y for x, y in zip(observed, maxima, strict=True))
                        )
                for t in (F(1, 10), F(1, 3), F(2, 5), F(3, 4), F(1)):
                    self.assertLessEqual(
                        sum(x >= t for x in maxima),
                        count(len(bank), d, 1, k, t, strict=True),
                    )

    def test_strict_and_rank_corners(self):
        self.assertEqual(count(10, 3, 1, 0, F(1, 10), strict=True), 10)
        self.assertEqual(count(100, 3, 1, 0, F(1, 10), strict=True), 50)
        self.assertEqual(count(100, 3, 1, 0, F(1, 3), strict=True), 12)
        self.assertEqual(count(100, 3, 1, 0, F(1, 3), strict=False), 15)
        self.assertEqual(count(100, 3, 1, 0, F(1), strict=True), 0)
        self.assertEqual(count(100, 3, 1, 1, F(3, 8), strict=True), 18)
        self.assertEqual(count(32_763, 64, 2, 0, F(1, 10), strict=True), 2304)
        self.assertEqual(count(32_765, 64, 2, 2, F(1, 10), strict=True), 2816)
        self.assertEqual(count(32_763, 64, 2, 0, F(1, 10), strict=False), 2540)

    def test_ties_and_scaling(self):
        for n in range(1, 8):
            for k in range(n):
                bank = [signs((2, 7, 3))] * n
                self.assertEqual(envelope(bank, k), (F(1, n - k),) * n)
                self.assertEqual(
                    envelope(bank, k),
                    envelope([[16 * x for x in row] for row in bank], k),
                )

    def test_invalid_bank(self):
        for row in (
            [],
            [[1, 2]],
            [[1, 2, 3, 4, 5]],
            [[1, 0, 3, 4]],
            [[True, 2, 3, 4]],
            [[1.0, 2, 3, 4]],
            [[1] * 4, [1] * 6],
        ):
            with self.assertRaises(ValueError):
                envelope(row)
        for k in (-1, True, 1, 0.0):
            with self.assertRaises(ValueError):
                envelope([[1] * 4], k)
        for t in (0, F(12, 11), True, float("nan"), 0.1):
            with self.assertRaises(ValueError):
                count(12, 4, 1, 0, t, strict=True)

    def test_table(self):
        self.assertEqual(
            (Path(__file__).resolve().parents[1] / "TABLES.md").read_text(),
            "\n".join(render()) + "\n",
        )

"""Pure scalar checks, including an exhaustive fixed-size alphabet."""

from itertools import permutations, product
import random
import unittest

from placement_bound import rules as r, totals


def views(a, b, n=4):
    def rotate(page, k):
        return page[-k:] + page[:-k]

    return [(rotate(a, k), rotate(b, k)) for k in range(n)]


class Partition(unittest.TestCase):
    def setUp(self):
        self.q = list(range(16))
        self.a = list(range(20, 36))
        self.b = list(range(40, 56))

    def test_exhaustive_short_arrays(self):
        # Exhaust all bijections of a fixed three-symbol vocabulary, keeping sentinels.
        moves = list(permutations(range(3)))
        for word in product((-1, 0, 1, 2), repeat=4):
            images = {tuple(m[x] if x >= 0 else x for x in word) for m in moves}
            for alt in product((-1, 0, 1, 2), repeat=4):
                self.assertEqual(r.first(word) == r.first(alt), alt in images)
                self.assertEqual(r.relations(word) == r.relations(alt), alt in images)

    def test_no_repetitions(self):
        for use in (True, False):
            self.assertEqual(
                r.classify(self.q, views(self.a, self.b), 20, use),
                dict(raw=1, selected=1, page=1, repeat=1),
            )

    def test_visible_neighbor(self):
        self.b[8] = self.b[7]
        for use in (True, False):
            self.assertEqual(
                r.classify(self.q, views(self.a, self.b), 20, use),
                dict(raw=4, selected=4 if use else 1, page=1, repeat=1),
            )

    def test_cue_can_be_informative(self):
        self.a[3] = self.a[1]
        self.assertEqual(
            r.classify(self.q, views(self.a, self.b), 20, True),
            dict(raw=4, selected=4, page=4, repeat=4),
        )

    def test_local_repeat_can_be_too_coarse(self):
        # Same previous-occurrence mask, different partitions.
        x = [8, 7, 8, 1]
        y = [8, 7, 7, 1]
        self.assertNotEqual(r.first(x), r.first(y))
        self.assertEqual(
            [a != i for i, a in enumerate(r.first(x))], [a != i for i, a in enumerate(r.first(y))]
        )

    def test_relabeling(self):
        rng = random.Random(7031)
        for _ in range(200):
            a = [20] + [rng.randrange(21, 36) for _ in range(15)]
            b = [rng.randrange(40, 52) for _ in range(16)]
            valid = list(range(56))
            rng.shuffle(valid)
            known = r.classify(self.q, views(a, b), 20, True)
            rename = lambda lst: [valid[v] for v in lst]
            self.assertEqual(
                r.classify(rename(self.q), views(rename(a), rename(b)), valid[20], True), known
            )
            self.assertEqual(r.classify(self.q, views(b, a), 20, True), known)

    def test_sentinels(self):
        observed = r.classify(self.q, views(self.a, [-1] * 16), 20, False)
        self.assertEqual(observed, dict.fromkeys(totals.LEVELS, 1))
        with self.assertRaises(ValueError):
            r.first([-2])

    def test_reject_nonunique_or_lost_answer(self):
        for gold, keep in ((16, True), (40, False), (0, True)):
            with self.assertRaises(ValueError):
                r.classify(self.q, views(self.a, self.b), gold, keep)
        self.a[4] = 20
        with self.assertRaises(ValueError):
            r.classify(self.q, views(self.a, self.b), 20, True)
        with self.assertRaises(ValueError):
            r.patterns([(1, 2), (1, 2)], 1)
        with self.assertRaises(ValueError):
            r.same_class((1, 3), (1, 4), 1)

    def test_totals_and_bounds(self):
        t = totals.Table(4)
        t.add(0, "span", True, dict(repeat=1, page=2, selected=3, raw=4))
        scope = {
            k: dict(
                questions=int(k in ("total", "span", "first")),
                rows=int(k in ("total", "span", "first")),
            )
            for k in totals.CUTS
        }
        g = t.report(scope)
        for j, k in enumerate(totals.LEVELS, 1):
            self.assertEqual(g["total"]["levels"][k]["upper_fraction"], j / 4)
            self.assertIsNone(g["math"]["levels"][k]["upper_fraction"])
        with self.assertRaises(ValueError):
            t.add(1, "math", True, dict(repeat=3, page=2, selected=3, raw=4))
        with self.assertRaises(ValueError):
            r.refine([1, 2], [0, 0])

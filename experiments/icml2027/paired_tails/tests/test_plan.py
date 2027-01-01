from collections import Counter
import random
import unittest
from paired_tails import (
    BATCH,
    BURN,
    DOMAINS,
    FIRST,
    GUARD,
    TILE,
    WIDTH,
    Host,
    Tail,
    Pair,
    allocate,
    evidence,
)
from paired_tails.scan import inputs


def tail(i, tiles=70, source="math_x"):
    return Tail(source, i // 100, i * 1_000_000, 131, 131 + tiles * TILE + 3)


def seats(n, source="math"):
    return [Host(FIRST + i // BATCH, i % BATCH, source) for i in range(n)]


class Plan(unittest.TestCase):
    def test_lock(self):
        self.assertEqual(inputs()["ordinary_targets"], 805306368)

    def test_minimum_distance_and_unused_read(self):
        for n in range(67, 131):
            a, b = seats(2)
            pair = Pair(tail(1, n), tail(2, n + 1), a, b)
            self.assertEqual(pair.length, min(n * TILE, WIDTH))
            self.assertGreaterEqual(pair.measured, TILE)
            self.assertGreaterEqual(pair.exchanged, TILE)
            self.assertLessEqual(pair.exchanged, pair.measured)
            self.assertEqual(pair.measured + pair.exchanged + GUARD, pair.length)
            first = WIDTH - pair.measured
            final_disrupted = WIDTH - pair.length + pair.exchanged - 1
            self.assertEqual(first - final_disrupted, 266241)
            for host, ((r, start, x), (q, y, stop)) in pair.spans(False):
                self.assertEqual(r, q)
                self.assertEqual(x, y)
                self.assertGreaterEqual(start, 131)
                self.assertEqual(stop - start, pair.length)
                self.assertIn(host, (a, b))

    def test_position_preserving_even_at_joins(self):
        p = Pair(tail(1, 71), tail(2, 114), *seats(2))

        def at(j, swap):
            ids = []
            for host, (earlier, later) in p.spans(swap):
                start = WIDTH - p.length
                if j < start:
                    ids.append((host, j))
                else:
                    i = j - start
                    r, x, _ = earlier if i < p.exchanged else later
                    ids.append((r, x + i - (p.exchanged if i >= p.exchanged else 0)))
            return ids

        for j in (
            0,
            WIDTH - p.length - 1,
            WIDTH - p.length,
            WIDTH - p.length + p.exchanged - 1,
            WIDTH - p.length + p.exchanged,
            WIDTH - p.measured,
            WIDTH - 1,
        ):
            a, b = at(j, False), at(j, True)
            self.assertEqual(Counter(a), Counter(b))
            self.assertEqual(
                a != b, WIDTH - p.length <= j < WIDTH - p.length + p.exchanged
            )

    def test_sources_updates_length_and_ties(self):
        candidates = [
            tail(i, t) for i, t in enumerate((68, 70, 71, 128, 130, 66, 80, 78))
        ]
        candidates += [tail(70, 67, "math_y"), tail(71, 71, "en_x")]
        hosts = seats(3) + [Host(FIRST + 1, 3, "math")]
        answer = allocate(candidates, hosts)
        self.assertEqual(len(answer), 1)
        self.assertEqual(
            (answer[0].first, answer[0].second), (candidates[3], candidates[4])
        )
        random.Random(42).shuffle(candidates)
        self.assertEqual(answer, allocate(candidates, hosts[::-1]))

    def test_strict_counts_by_token(self):
        cs = [tail(1, 68), tail(2, 82)]
        zero = dict.fromkeys(DOMAINS, 0)
        d = evidence(cs, seats(2), zero, dict(zero, math=2))
        pair = allocate(cs, seats(2))[0]
        for swap, key in ((False, "intact_strict"), (True, "exchanged_strict")):
            count = 0
            for _, parts in pair.spans(swap):
                history = 0
                last = None
                for parent, lo, hi in parts:
                    for j in range(lo, hi):
                        if last != (parent, j):
                            history = 0
                        count += history >= BURN
                        history += 1
                        last = parent, j + 1
            self.assertEqual(count, d["total"][key])
        self.assertEqual(d["total"]["crossed"], 2 * pair.exchanged)

    def test_invalid_or_reused(self):
        a, b = seats(2)
        pair = lambda x, y: Pair(x, y, a, b)
        x = tail(1)
        for f in (
            lambda: pair(x, x),
            lambda: pair(tail(2, 66), x),
            lambda: pair(tail(2, 67, "math_b"), x),
            lambda: Pair(x, tail(2), a, Host(FIRST + 1, 3, "math")),
            lambda: Pair(x, tail(2), a, a),
            lambda: allocate([x, x], [a, b]),
            lambda: allocate([x], [a, Host(FIRST, 0, "en")]),
            lambda: Tail("math_", 1, 2, 3, 800_000),
            lambda: Tail("math_a", True, 2, 3, 800_000),
            lambda: Tail("math_a", 1, 2, 3, BURN + 3),
            lambda: Host(FIRST, BATCH, "math"),
        ):
            with self.assertRaises(ValueError):
                f()

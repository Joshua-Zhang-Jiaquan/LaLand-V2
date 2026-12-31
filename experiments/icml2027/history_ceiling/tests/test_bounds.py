from collections import Counter
from functools import lru_cache
from itertools import combinations_with_replacement
import unittest
from history_ceiling import WIDTH, HISTORY, bound, ceilings, marginal, shortages
from history_ceiling.run import difference


def enumerate_units(width, history, unit, once):
    # A separate exact optimizer enumerates every row length, with no marginal rule.
    @lru_cache(None)
    def best(lengths, slots):
        if not slots:
            return 0
        optimum = 0
        for k, length in enumerate(lengths):
            for take in range(history + unit, min(length, width) + 1):
                left = 0 if once else length - take
                next_lengths = tuple(sorted(lengths[:k] + (left,) + lengths[k + 1 :]))
                optimum = max(
                    optimum, (take - history) // unit + best(next_lengths, slots - 1)
                )
        return optimum

    return best


class BoundTest(unittest.TestCase):
    def test_exhaustive(self):
        checked = 0
        for width in range(3, 9):
            for history in range((width + 1) // 2, width):
                for unit in range(1, width - history + 1):
                    for once in (False, True):
                        exact = enumerate_units(width, history, unit, once)
                        for pair in combinations_with_replacement(
                            range(2 * width + 2), 2
                        ):
                            for slots in (0, 1, 2, 3):
                                got = bound(
                                    Counter(pair), slots, width, history, unit, once
                                )
                                self.assertEqual(
                                    exact(pair, slots),
                                    got["units"],
                                    (pair, slots, width, history, unit, once),
                                )
                                self.assertLessEqual(got["segments"], slots)
                                checked += 1
        self.assertGreater(checked, 20000)

    def test_discarding_unused_remainder_can_improve_blocks(self):
        # Two segments of 9 score 4 blocks, 10+8 scores only 3.
        self.assertEqual(marginal(18, 10, 5, 2, False), (2, 2))
        self.assertEqual(marginal(18, 10, 5, 2, True), (2,))
        self.assertEqual(marginal(WIDTH, WIDTH, HISTORY + 1, 256, False), (1023,))

    def test_history_and_caps(self):
        self.assertEqual(marginal(HISTORY + 1, WIDTH, HISTORY + 1, 1, False), ())
        self.assertEqual(marginal(HISTORY + 1, WIDTH, HISTORY, 1, False), (1,))
        self.assertEqual(
            marginal(WIDTH * 2, WIDTH, HISTORY + 1, 1, False), (HISTORY - 1,) * 2
        )
        self.assertEqual(
            marginal(WIDTH * 2, WIDTH, HISTORY + 1, 1, True), (HISTORY - 1,)
        )

    def test_cannot_shift_between_domains(self):
        d = ceilings(
            {"a": Counter({WIDTH: 4}), "b": Counter()}, {"a": 1, "b": 8}, HISTORY + 1
        )
        self.assertEqual(
            d["disjoint"]["1"]["total"],
            dict(units=HISTORY - 1, segments=1, eligible_records=4),
        )

    def test_complement(self):
        self.assertEqual(
            difference(Counter({4: 7, 9: 1}), Counter({4: 6})), Counter({4: 1, 9: 1})
        )
        with self.assertRaises(ValueError):
            difference(Counter({4: 7}), Counter({5: 1}))

    def test_threshold_integer_rounding(self):
        ans = shortages(0, 1536, HISTORY + 1)
        self.assertEqual(ans["1"]["targets"], 8053064)
        self.assertEqual(ans["1"]["extra_full_width_records_at_least"], 31)
        self.assertEqual(shortages(8053064, 1536, HISTORY + 1)["1"]["shortfall"], 0)
        self.assertEqual(
            shortages(8053063, 1536, HISTORY + 1)["1"][
                "extra_full_width_records_at_least"
            ],
            1,
        )

    def test_fail_closed(self):
        for args in [
            (1, 4, 1, 1, False),
            (-1, 4, 2, 1, False),
            (1, 4, 2, 0, False),
            (True, 4, 2, 1, False),
            (2, 4, 2, 3, False),
            (2, 4, 2, 1, 1),
        ]:
            with self.assertRaises(ValueError):
                marginal(*args)
        for counts in ({2: 0}, {2: False}, {2: -1}):
            with self.assertRaises(ValueError):
                bound(counts, 1, 8, 4, 1, False)

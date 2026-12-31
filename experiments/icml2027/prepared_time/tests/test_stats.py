"""Generated cross-checks of the paired timing arithmetic."""

import copy
import unittest
from statistics import median

from prepared_time.stats import summarize, split, ORDERS


def generated():
    reference = {"C": "full", "D": "append"}
    blocks = []
    for i, order in enumerate(("ABCD", *ORDERS)):
        rows = []
        for k in order:
            fixed = 101 if i == 0 else i
            total = fixed * (6 if k == "A" else 1)
            cpu = [1, 2, 3, total, 4]
            rows.append(dict(path=k, observed=reference["D" if k in "BD" else "C"],
                             cpu=cpu, wall=[2 * v for v in cpu]))
        blocks.append(rows)
    return reference, blocks


class TestArithmetic(unittest.TestCase):
    def test_paired(self):
        ref, blocks = generated()
        d = summarize(blocks, ref)
        ratios = [(10 + 6 * i) / (10 + i) for i in (1, 2, 3, 4)]
        for clock, scale in (("cpu", 1), ("wall", 2)):
            stats = d[clock]
            self.assertEqual(stats["ratios"]["AD"]["total"]["values"], ratios)
            self.assertEqual(stats["ratios"]["AD"]["total"]["median"], median(ratios))
            self.assertEqual(stats["median_ns"]["A"]["decode"], scale * 18)
            self.assertEqual(stats["median_ns"]["D"]["prefill"], scale * 3)
            self.assertEqual(stats["median_ns"]["B"]["through_first"], scale * 6)

    def test_corruption(self):
        ref, blocks = generated()
        for i in range(5):
            for key, value in (("path", "F"), ("observed", "stale"),
                               ("wall", [1, 2, 3, 4, True]), ("cpu", [1, 2, 3, 4])):
                bad = copy.deepcopy(blocks)
                bad[i][0][key] = value
                with self.assertRaises(ValueError):
                    summarize(bad, ref)
        for bad in (blocks[1:], blocks[:-1], blocks * 2, blocks[::-1]):
            with self.assertRaises(ValueError):
                summarize(bad, ref)
        with self.assertRaises(ValueError):
            split([0, 2, 3, 4, 5])

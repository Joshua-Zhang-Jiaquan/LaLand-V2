"""Standard-library tests of generated geometry and label semantics."""

from dataclasses import replace
from unittest import TestCase

from frozen_pairs import SPLITS
from frozen_pairs.protocol import SOURCE, cases, identity, score


class Protocol(TestCase):
    def test_commitments_and_execution_order(self):
        info = identity()
        self.assertEqual(info["source"], SOURCE)
        self.assertEqual(
            info["after"], "28a35337fad822235e4e070641b3f834e36e00b9330d253c887fa891fe4b624d"
        )
        records = list(cases())
        self.assertEqual(len(records), 288)
        for split, region in SPLITS.items():
            items = records[region.start // 4 : region.stop // 4]
            self.assertEqual({case.split for case in items}, {split})
            if split == "binding":
                self.assertEqual(
                    [(x.group, x.query) for x in items],
                    [(i, j) for i in range(12) for j in range(4)],
                )
            else:
                self.assertEqual(
                    [x.group for x in items], list(range(192 if split == "fit" else 24))
                )
            length = 640 if split in ("fit", "short") else 1280
            self.assertTrue(all(len(x.q.rows[0]) == length + 32 for x in items))

    def test_page_bits_follow_the_observed_pair(self):
        for case in cases():
            selected = [list(case.pages[:: 1 if i % 2 else -1]) for i in range(4)]
            bits, labels = score(case, selected)
            self.assertEqual(labels, [1, 0, 0, 1])
            for expected, row, pages in zip(bits, case.q.rows, selected, strict=True):
                self.assertEqual(expected, tuple(row[16 * p + 15] - 80 for p in pages))

    def test_reject_missed_pages_and_reversed_unequal_rows(self):
        for case in (next(cases()), next(x for x in cases() if x.split == "binding")):
            a, b, c, d = case.q.rows
            chosen = [case.pages] * 4
            # Merely checking equality would miss this swap.
            swapped = replace(case, q=replace(case.q, rows=(a, c, b, d)))
            with self.assertRaises(ValueError):
                score(swapped, chosen)
            for pair in ((-1, 0), (0, 0), (2, 3), (False, 18), (0, len(a) // 16 - 3)):
                with self.assertRaises(ValueError):
                    score(case, [pair, *chosen[1:]])

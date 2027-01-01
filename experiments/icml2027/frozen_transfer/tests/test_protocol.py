"""Standard-library checks using generated inputs and public panel commitments."""

from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from frozen_pairs.protocol import SOURCE
from frozen_transfer import NAMESPACES, VIEWS
from frozen_transfer.protocol import addresses, cases, identity, score
from pair_access.lookup import direct


class Protocol(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proof = identity()
        cls.panel = cases(cls.proof["inventories"])

    def test_order_and_coverage(self):
        self.assertEqual(self.proof["reader"]["source"], SOURCE)
        self.assertEqual(NAMESPACES, ("reused", "replica"))
        self.assertEqual(VIEWS, ("fresh", "common", "split", "unseen", "distractors"))
        self.assertEqual(len(self.panel), 480)
        for index, (view, item) in enumerate(self.panel):
            self.assertEqual(view, VIEWS[index // 4 % 5])
            self.assertEqual(item.row_index, tuple(i ^ (index % 4) for i in range(4)))
            selected = [direct(row[:-32]) for row in item.q.rows]
            addresses(item, selected)
            bits, labels = score(view, item, selected)
            self.assertEqual(labels, [1, 0, 0, 1])
            for i, (row, pages, observed) in enumerate(zip(item.q.rows, selected, bits)):
                expected = {row[-48:-40]: i // 2, row[-40:-32]: i % 2}
                self.assertEqual(observed, tuple(expected[row[16*p:16*p+8]] for p in pages))

    def test_changed_inventory_on_last_view(self):
        bad = deepcopy(self.proof["inventories"])
        bad["replica"]["distractors"] = bad["reused"]["distractors"]
        with self.assertRaisesRegex(ValueError, "inventory"):
            cases(bad)

    def test_native_order_and_missing_pages(self):
        _, item = self.panel[0]
        selected = [direct(row[:-32]) for row in item.q.rows]
        p, q = selected[0]
        for wrong in ((p, p), (q, p), (p, -1), (True, q), (p, 79)):
            with self.assertRaises(ValueError):
                addresses(item, [wrong, *selected[1:]])

    def test_changed_bits_under_fixed_distractors(self):
        view, item = self.panel[16]
        self.assertEqual(view, "distractors")
        selected = [direct(row[:-32]) for row in item.q.rows]
        a, b, c, d = item.q.rows
        altered = bytearray(a)
        altered[16 * selected[0][0] + 8] ^= 1
        for rows in ((a, c, b, d), (bytes(altered), b, c, d)):
            changed = replace(item, q=replace(item.q, rows=rows))
            with self.assertRaises(ValueError):
                score(view, changed, selected)
        with self.assertRaises(ValueError):
            score("unseen", item, selected)

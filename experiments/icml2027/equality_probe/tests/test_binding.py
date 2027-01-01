"""Prove that each layout separately balances fixed-history and fixed-query views."""
import unittest
from collections import Counter

from equality_probe.binding import ADDRESSES, LAYOUTS, inventory, panel
from equality_probe.design import LABELS


class BindingTests(unittest.TestCase):
    def test_invariants(self):
        self.assertEqual(inventory(), "5c121a4e348c0025d2f1daddb9742a572fa6518de235e2b91522731b551b3c9f")
        self.assertEqual(1280 - (max(ADDRESSES) * 16 + 15) - 1, 400)
        noise = set()
        for i in range(LAYOUTS):
            questions = panel(i)
            self.assertEqual(len(questions), 4)
            self.assertEqual(len({t.q.noise for t in questions}), 1)
            noise.add(questions[0].q.noise)
            self.assertEqual(len({t.pages for t in questions}), 4)
            for t in questions:
                self.assertEqual(sorted(t.row_index), list(range(4)))
                self.assertEqual(len({r[-48:] for r in t.q.rows}), 1)
                self.assertEqual(len({r[:1264] for r in t.q.rows}), 4)
                for row, label in zip(t.q.rows, LABELS, strict=True):
                    self.assertEqual(len(row), 1312)
                    self.assertEqual(bytes(32), row[-32:])
                    self.assertEqual(Counter(x for x in row if x >= 80), {80: 2, 81: 2})
                    lookup = {row[p*16:p*16+8]: p for p in ADDRESSES}
                    self.assertEqual(len(lookup), 4)
                    a, b = lookup[row[-48:-40]], lookup[row[-40:-32]]
                    self.assertEqual(t.pages, tuple(sorted((a, b))))
                    self.assertEqual(label, 90 + int(row[16*a+15] == row[16*b+15]))
            for ab in range(4):
                fixed = [t.q.rows[t.row_index[ab]] for t in questions]
                self.assertEqual(len({r[:1264] for r in fixed}), 1)
                self.assertEqual(len({r[1264:] for r in fixed}), 4)
                self.assertCountEqual([LABELS[t.row_index[ab]] for t in questions], LABELS)
        self.assertEqual(len(noise), LAYOUTS)

    def test_no_extra_layouts(self):
        for i in (False, -1, 12, 1.0):
            with self.assertRaises(ValueError):
                panel(i)

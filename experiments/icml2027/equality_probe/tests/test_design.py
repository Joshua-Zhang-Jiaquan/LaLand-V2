from collections import Counter
import unittest

from equality_probe.design import (
    EDITS, FAMILIES, LABELS, LENGTHS, PAGES, UPDATES, inventory, modes, quartet,
)


class DesignTests(unittest.TestCase):
    def test_all_families(self):
        seen = set()
        for fit in (True, False):
            for i in range(UPDATES if fit else FAMILIES):
                ref = quartet(fit, i, 640)
                self.assertEqual(sorted(ref.order), list(range(4)))
                self.assertNotIn(ref.noise, seen)
                seen.add(ref.noise)
                for n in LENGTHS[:1] if fit else LENGTHS:
                    q = quartet(fit, i, n)
                    self.assertEqual(q.order, ref.order)
                    self.assertEqual(q.noise, ref.noise)
                    self.assertEqual(
                        [j for j in range(n + 32) if len({r[j] for r in q.rows}) > 1],
                        list(EDITS),
                    )
                    for k, row in enumerate(q.rows):
                        self.assertEqual(len(row), n + 32)
                        self.assertEqual(row[:624], ref.rows[k][:624])
                        self.assertEqual(row[-48:], ref.rows[k][-48:])
                        self.assertEqual(row[-32:], bytes(32))
                        self.assertTrue(max(row) < 82)
                        bits = tuple(row[j] for j in EDITS)
                        self.assertEqual(bits, (80 + k // 2, 80 + k % 2))
                        self.assertEqual(sum(t >= 80 for t in row), 2)
                        self.assertEqual(LABELS[k], 90 + int(bits[0] == bits[1]))
                        keys = [row[p * 16:p * 16 + 8] for p in PAGES]
                        self.assertCountEqual(keys, [row[-48:-40], row[-40:-32]])
                        self.assertEqual(len(set(row[-48:-32])), 16)
                        self.assertTrue(all(Counter(row)[v] == 2 for v in row[-48:-32]))
        self.assertEqual(EDITS[1] - EDITS[0] - 1, 287)
        self.assertEqual([n - EDITS[1] - 1 for n in LENGTHS], [336, 976])
        self.assertEqual(inventory(), "4a592027b12fae72442f73ba41776cc41f10a64aea326925b099619145e1b72b")

    def test_bounds(self):
        for case in ((False, -1, 640), (False, 24, 640), (True, 192, 640),
                     (True, 0, 1280), (True, False, 640), (False, 4, 32), (0, 1, 640)):
            with self.assertRaises(ValueError):
                quartet(*case)
        with self.assertRaises(ValueError):
            modes("F1")

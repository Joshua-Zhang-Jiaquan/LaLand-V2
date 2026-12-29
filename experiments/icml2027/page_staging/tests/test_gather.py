"""Direct checks against a dense immutable gather, with physical payload instrumentation."""

from collections import Counter
import unittest

import torch
from architecture.archive import Pages
from page_staging.gather import gather


class HistoryCheck(unittest.TestCase):
    def setUp(self):
        self.old = torch.arange(2 * 6 * 2 * 16 * 3).view(2, 6, 2, 16, 3).float()
        self.now = (self.old[:, :4] + 7000).clone()
        self.first = torch.tensor([[[4, 3, 4]], [[5, -1, 1]]])
        self.size = 2 * 16 * 3 * 4

    @torch.no_grad()
    def test_repeated(self):
        meter = Counter()
        data, bank = gather(self.old, None, None, self.first, extend=False, tail=True, counts=meter)
        self.assertTrue(torch.equal(data, Pages((self.old,)).token_read(self.first)))
        self.assertEqual(meter["old_bytes"], 5 * self.size)
        self.assertEqual(meter["padded_slots"], 1)
        self.assertEqual(meter["bank_bytes"], 6 * self.size)
        self.assertNotEqual(data.data_ptr(), bank.data.data_ptr())
        data.zero_()
        again, saved = gather(
            self.old, None, bank, self.first, extend=True, tail=True, counts=meter
        )
        self.assertIs(saved, bank)
        self.assertTrue(torch.equal(again, Pages((self.old,)).token_read(self.first)))
        self.assertEqual(meter["old_slots"], 5)
        self.assertEqual(meter["reused_valid_slots"], 5)
        ids = torch.cat(
            (self.first, torch.tensor([[[7, -1, 0], [9, 6, 3]], [[4, 9, 8], [7, 1, -1]]])), 1
        )
        out, saved = gather(self.old, self.now, bank, ids, extend=True, tail=True, counts=meter)
        self.assertTrue(torch.equal(out, Pages((self.old, self.now)).token_read(ids)))
        self.assertEqual(meter["old_bytes"], 9 * self.size)
        self.assertEqual(meter["new_bytes"], 6 * self.size)
        self.assertEqual(meter["reused_bytes"], 12 * self.size)
        self.assertEqual(meter["padded_slots"], 3)
        self.assertTrue(torch.equal(saved.data, out[:, -1:]))
        self.assertEqual(saved.data.untyped_storage().nbytes(), 6 * self.size)
        # Decoding never edits the prior branch, even when a longer sibling exists.
        self.assertTrue(torch.equal(bank.data, again))

    @torch.no_grad()
    def test_checked_first_block(self):
        for changed, extension in [(True, True), (False, False)]:
            with self.subTest(changed=changed, extension=extension):
                m = Counter()
                _, bank = gather(
                    self.old, None, None, self.first, extend=False, tail=True, counts=m
                )
                ids = self.first.clone()
                if changed:
                    ids[1, 0, 2] = 0
                out, closed = gather(
                    self.old, self.now, bank, ids, extend=extension, tail=False, counts=m
                )
                self.assertTrue(torch.equal(out, Pages((self.old,)).token_read(ids)))
                self.assertIsNone(closed)
                self.assertEqual(m["old_slots"], 10)
                self.assertEqual(m["reused_slots"], 0)

    @torch.no_grad()
    def test_missing_and_new(self):
        ids = torch.tensor([[[0, 1, 5]], [[1, -1, 10]]])
        m = Counter()
        out, bank = gather(None, self.old[:, :2], None, ids, extend=False, tail=True, counts=m)
        self.assertTrue(torch.equal(out, Pages((self.old[:, :2],)).token_read(ids)))
        self.assertEqual(m["new_slots"], 3)
        self.assertEqual(m["padded_slots"], 3)
        out, closed = gather(
            self.old[:, :2], self.old[:, 2:], bank, ids, extend=True, tail=False, counts=m
        )
        self.assertTrue(torch.equal(out, Pages((self.old,)).token_read(ids)))
        self.assertEqual(m["reused_slots"], 0)
        self.assertEqual(m["new_slots"], 4)
        self.assertEqual(m["old_slots"], 3)
        self.assertIsNone(closed)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            gather(self.old, None, None, self.first, extend=False, tail=False, counts=Counter())
        with torch.no_grad():
            for bad in [self.first.float(), self.first[:, :, :2], self.first[:1]]:
                with self.assertRaises(ValueError):
                    gather(self.old, None, None, bad, extend=False, tail=False, counts=Counter())

import unittest

import torch

from revision_order import lookup, candidates
from revision_order.routes import checked
from revision_order.training import entry


class Order(unittest.TestCase):
    def test_eligibility(self):
        g = torch.Generator().manual_seed(48)
        query = torch.randint(20, 90, (5, 1, 16), generator=g)
        pages = torch.randint(20, 90, (5, 1, 2, 16), generator=g)
        query[:, :, -4:] = torch.arange(1, 5)
        pages[:, :, 0, :4] = torch.arange(1, 5)
        pages[:, :, 1, 11:15] = torch.arange(1, 5)
        pages[1, 0, 1, 11:] = torch.arange(5)
        pages[2, 0, 0, 6:10] = torch.arange(1, 5)
        pair = torch.tensor([[[1, 6]], [[6, 2]], [[4, 7]], [[6, -1]], [[6, 2]]])
        yes, later, earlier = candidates(query, pair, pages)
        self.assertEqual(yes.flatten().tolist(), [True, False, False, False, True])
        self.assertEqual(later[0, 0].tolist(), [6, 1])
        self.assertEqual(earlier[-1, 0].tolist(), [2, 6])
        self.assertTrue(torch.equal(later[~yes], earlier[~yes]))
        pages[0, 0, 0, 4] = 99
        pages[0, 0, 1, 15] = 77
        self.assertTrue(torch.equal(yes, candidates(query, pair, pages)[0]))

    def test_causal(self):
        x = torch.randint(
            100,
            900,
            (2, 32, 16),
            generator=torch.Generator().manual_seed(9),
            dtype=torch.int32,
        )
        for p in (1, 6, 15):
            x[:, p, 8:12] = torch.arange(1, 5)
        x[:, 15, -4:] = torch.arange(1, 5)
        a = checked(x.numpy().reshape(2, -1), [256])
        self.assertTrue(a[1].all())
        x[:, 16:, :] = 0
        b = lookup(x, torch.tensor([16]))
        for left, right in zip(a, b, strict=True):
            self.assertTrue(torch.equal(left, right))
        with self.assertRaises(ValueError):
            lookup(x, torch.tensor([17]))

    def test_label_scoring(self):
        stat = entry("update", [4, 8], [4, 8], True, [8, 4], [4, 8])
        self.assertEqual(stat["native_stale_first"], 1)
        self.assertEqual(stat["later_gain"], 1)
        self.assertEqual(stat["earlier_changes"], 0)
        self.assertEqual(stat["both_versions"], 1)
        with self.assertRaises(ValueError):
            entry("update", [4, 8], [4, 8], True, [8, 4], [4, 9])

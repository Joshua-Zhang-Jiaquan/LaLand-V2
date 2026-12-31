"""Counterexamples using generated token sequences and the actual finite index."""

import unittest

from offset_filter.identity import EXAMPLES, sweep, trace


class Identity(unittest.TestCase):
    def test_preceding_winner_mismatch_neither_required_nor_sufficient(self):
        cut = trace(*EXAMPLES["cutoff"])[-1]
        self.assertEqual(cut["depths"], [1, 1, 1, 0])
        self.assertTrue(cut["prior_winner_mismatch"] and cut["changed"])
        miss = trace(*EXAMPLES["mismatch"])[-1]
        self.assertTrue(miss["prior_winner_mismatch"])
        self.assertFalse(miss["changed"])
        lost = trace(*EXAMPLES["losers"])[-1]
        self.assertEqual(lost["cause"], "cutoff")
        self.assertTrue(lost["prior_mismatch"] and lost["changed"])
        self.assertFalse(lost["prior_winner_mismatch"])

    def test_change_can_surface_later(self):
        _, middle, final = trace(*EXAMPLES["inherited"])
        self.assertEqual(middle["tokens"], "ZZ")
        self.assertFalse(middle["changed"])
        self.assertEqual(final["depths"], [2, 1])
        self.assertTrue(final["changed"])
        self.assertFalse(final["prior_mismatch"])

    def test_clip_can_favor_an_older_source(self):
        row = trace(*EXAMPLES["clipped"])[-1]
        self.assertEqual((row["tokens"], row["depths"]), ("BA", [0, 1]))
        self.assertEqual(row["cause"], "clip")
        self.assertTrue(row["changed"])
        self.assertFalse(row["prior_mismatch"])

    def test_distinct_successors_can_pool_to_equality(self):
        row = trace(*EXAMPLES["pooled"])[-1]
        self.assertEqual((row["tokens"], row["depths"]), ("BABA", [1, 1, 0, 0]))
        self.assertFalse(row["changed"])

    def test_all_masks(self):
        self.assertEqual(sweep(), dict(same=71, cutoff=39, clip=10, both=8))

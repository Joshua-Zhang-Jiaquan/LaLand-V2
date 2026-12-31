from collections import Counter
import unittest

import numpy as np

from suffix_verify.causal import History
from suffix_history_verify import lookup, paired


class TestPostings(unittest.TestCase):
    def test_normalized_ties_and_temporal_alignment(self):
        state = History()
        for item in (1, 2, 3, 4, 8, 1, 2, 3, 4):
            state.observe(item)
        num, length, _, first = lookup.ballot(state)
        self.assertEqual((num, length, first), (1, 4, {8: 1}))
        for item in (8, 9, 1, 2, 3, 4):
            state.observe(item)
        num, length, _, second = lookup.ballot(state)
        self.assertEqual((num, length, second), (2, 4, first))

    def test_age_and_crop_are_different(self):
        for position, older, strict in ((49152, False, False), (49151, True, False),
                                        (48896, True, False), (48895, True, True)):
            doc = np.arange(65536) + 1000
            doc[position-4:position+1] = [1, 2, 3, 4, 5]
            doc[-260:-255] = [1, 2, 3, 4, 5]
            counts = Counter()
            active, probability, old, distant, _ = lookup.observe(doc, counts)
            self.assertTrue(active[0] and probability[0] == 1)
            self.assertEqual(old[0], older)
            self.assertEqual(distant[0], strict)
            # The five-ID repeat also supplies a shifted four-ID cue one step later.
            self.assertEqual(counts["active"], 2)
            self.assertEqual(counts["correct"], 1)
            self.assertEqual(counts["age_sum"], 2 * (65280 - position))

    def test_donation_geometry(self):
        a = np.arange(65536)
        b = a + 1
        swapped = lookup.exchange(a, b)
        np.testing.assert_array_equal(swapped[:49152], b[:49152])
        np.testing.assert_array_equal(swapped[49152:], a[49152:])
        np.testing.assert_array_equal(lookup.exchange(swapped, a), a)
        with self.assertRaises(ValueError):
            lookup.exchange(a, a)


class TestPairs(unittest.TestCase):
    def test_domains_keep_realized_weights(self):
        domains, idx = paired.sampling()
        x = np.zeros(55)
        x[domains["zh"]] = 1
        result = paired.interval(x, domains, idx)
        self.assertEqual(result["ci95"], [7/55, 7/55])
        self.assertEqual(result["mean"], 7/55)
        robust = paired.sensitivity(x, domains)
        self.assertEqual(robust["omit_domain"]["zh"], 0)
        self.assertEqual(robust["omit_domain"]["math"], 7/39)
        self.assertEqual(robust["omit_pair"], [6/54, 7/54])

    def test_pair_unit_and_slot_weight(self):
        x = np.zeros((110, 256))
        x[0, ::32] = 64
        x[1, 1::32] = -64
        result = paired.pairs(x)
        self.assertEqual(paired.signs(result["all"]), (0, 0, 55))
        self.assertEqual(paired.signs(result["first"]), (1, 0, 54))
        self.assertEqual(paired.signs(result["later"]), (0, 1, 54))

    def test_only_sparse_memory_changes(self):
        base = np.ones((110, 256))
        abstain = (np.zeros_like(base, dtype=bool), np.zeros_like(base))
        hits = (np.ones_like(base, dtype=bool), np.ones_like(base))
        cache = dict.fromkeys(lookup.VIEWS, abstain)
        cache["65"] = hits
        old = np.zeros_like(base, dtype=bool)
        old[:, ::2] = True
        x = paired.effects(base, cache, old)
        self.assertTrue((x["posterior_length"] > 0).all())
        for k in ("posterior_gain", "posterior_swap"):
            np.testing.assert_allclose(x[k], x["posterior_length"])
        self.assertLess(x["extra"].mean(), 0)
        self.assertEqual(x["remaining"][:, ::2].sum(), 0)
        self.assertEqual(x["older_correct"][:, 1::2].sum(), 0)
        y = paired.effects(base * 2, cache, old)
        gap = paired.between(y, x)
        np.testing.assert_allclose(gap["gain_F2_minus_F1"], x["posterior_gain"] - y["posterior_gain"])
        np.testing.assert_allclose(gap["length_F2_minus_F1"], x["posterior_length"] - y["posterior_length"])

    def test_thresholds_require_strict_lower_bounds(self):
        rows = {k: dict(ci95=[.01, .1]) for k in (
            "posterior_length", "posterior_gain", "posterior_swap", "over_fixed", "extra"
        )}
        self.assertTrue(all(paired.gates(rows).values()))
        rows["over_fixed"]["ci95"][0] = 0
        rows["posterior_swap"]["ci95"][0] = -1e-5
        self.assertEqual(paired.gates(rows), dict(length=True, iteration=False, older=False))

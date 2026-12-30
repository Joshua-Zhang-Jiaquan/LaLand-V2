"""Cross-check the conditional fixtures against an independent complete-prefix scan."""

import unittest

import numpy as np

from bridge_probe.conditional import ConditionalIndex
from direct_match import guard, independent, synthetic


class Paired(unittest.TestCase):
    def test_original_and_block_aligned(self):
        count = 0
        for i, width in enumerate(synthetic.WIDTHS):
            for row in synthetic._family(synthetic.SEED + i, width).values():
                tokens = row.prefix.ravel()
                index = ConditionalIndex().extend(tokens)
                original = guard.decide(
                    row.prefix[-1], row.prefix[1:3], row.proposals, index.frequency
                )
                # Four historical pages plus one visible page exercise the decision alone.
                # Add a sixth page at the beginning to match the model's block alignment.
                # Choose a bucket absent from the original index so no count can change.
                filler = next(
                    x for x in range(65536) if not index.frequency[independent._bucket(x, x)]
                )
                aligned = np.r_[np.full(16, filler, np.int64), tokens]
                recount = independent.reconstruct(aligned, (2, 3), row.proposals)
                self.assertEqual(tuple(original), recount)
                count += 1
        self.assertEqual(count, 252)

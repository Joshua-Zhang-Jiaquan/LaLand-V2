"""Exercise the real 16-row input dimensions without weights, CUDA or training data."""

from unittest import TestCase

import numpy as np
import torch

from state_loop import recipe
import state_scale as scale
from training import objective


class Generated:
    def __init__(self, width):
        self.begin = 176
        self.width = width
        self.rows = [dict(answers=[]) for _ in range(16)]
        # Force a segment crossing, a group crossing, a 256 + 1 tail and last slot.
        self.rows[2]["answers"] = [(4094, 4098)]
        self.rows[3]["answers"] = [(65534, 65538)]
        self.rows[10]["answers"] = [(128, 385)]
        self.rows[15]["answers"] = [(0, 1), (width - 1, width)]
        self.ids = np.arange(width, dtype=np.int64) % 248070
        self.seen = []

    def get(self, i):
        j = i - self.begin
        if not 0 <= j < 16:
            raise AssertionError("the materializer changed the cursor")
        self.seen.append(j)
        active = np.zeros(self.width, dtype=np.bool_)
        for start, end in self.rows[j]["answers"]:
            active[start:end] = True
        return self.ids, active


class FullPlans(TestCase):
    def test_serial_eight_rank_plan(self):
        self.assertEqual(torch.get_num_threads(), 1)
        for width, step in ((131072, 10883), (262144, 11395), (524288, 11651)):
            self.assertEqual(scale.STEPS[step - 1][1:], (width, 16))
            for arm in recipe.ROSTER:
                with self.subTest(width=width, arm=arm):
                    self.batch(arm, width, step)

    def batch(self, arm, width, step):
        raw, exact = Generated(width), Generated(width)
        cfg = recipe.Recipe(**recipe.design(arm))
        batch = objective.Batch.from_rows(raw.rows, width)
        self.assertEqual((batch.plain, batch.labels), (12, 267))
        count = []
        seen = []
        full = torch.arange(4096)
        for rank in range(8):
            rank_count = 0
            for indices in objective.placements(raw.rows, rank, 8, False):
                (j,) = indices
                row, linked, seeds = scale.inputs(
                    raw, raw.begin, indices, step, "cpu", cfg
                )
                native, flag, prior = objective.inputs(
                    exact, exact.begin, indices, step, "cpu", cfg
                )
                self.assertEqual(seeds, prior)
                self.assertEqual(seeds, [42 + 64 * step + j])
                self.assertTrue(torch.equal(linked, flag))
                for left, right in zip(row[:3], native[:3], strict=True):
                    self.assertEqual(left.dtype, right.dtype)
                    self.assertTrue(torch.equal(left, right))
                self.assertTrue(torch.equal(row[-1].row.weight, native[-1]))
                cuts = range(0, width, 4096)
                # Linked rows can be almost entirely empty. Compare every tile
                # in forward order and reuse the very same plan in reverse.
                expected = (
                    [s.nonzero().flatten() for s in native[-1].flatten().split(4096)]
                    if linked.item()
                    else [full] * len(cuts)
                )
                rank_count += sum(map(len, expected)) if linked.item() else 0
                for order in (range(len(cuts)), reversed(range(len(cuts)))):
                    for k in order:
                        start = cuts[k]
                        part = row[-1][:, start // 32 : (start + 4096) // 32]
                        self.assertEqual(part.offset, start)
                        self.assertTrue(torch.equal(part.index, expected[k]))
                        self.assertTrue(
                            torch.equal(
                                part.weight.flatten(),
                                native[-1].flatten()[start : start + 4096],
                            )
                        )
                seen.append(j)
            count.append(rank_count)
        self.assertEqual([0, 0, 261, 4, 0, 0, 0, 2], count)
        self.assertEqual(sum(count), batch.labels)
        self.assertEqual(raw.seen, seen)
        self.assertEqual(exact.seen, seen)
        self.assertEqual(sorted(seen), list(range(16)))

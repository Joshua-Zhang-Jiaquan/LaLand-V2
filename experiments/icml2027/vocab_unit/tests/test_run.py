"""Tiny generated one-thread tests for the guarded integration environment."""

import json
from unittest import TestCase

import torch

from vocab_unit import run
from vocab_unit.exercise import Head, segment
from vocab_unit.validate import verify
from vocab_unit.workspace import Scratch, _Loss, distinct

CPU = torch.device("cpu")


class Mirror(TestCase):
    def test_complete_mirror_and_rng(self):
        state = torch.get_rng_state().clone()
        report = verify(json.loads(json.dumps(run(CPU), allow_nan=False)))
        self.assertEqual(report["checks"]["exact_pairs"], 20)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))

    def test_unsupported_execution(self):
        for bad in ("cpu", torch.device("cpu:0"), torch.device("meta"), torch.device("cuda")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run(bad)
        with torch.no_grad(), self.assertRaises(ValueError):
            run(CPU)

    def test_scratch_alias_reentry_and_mutation(self):
        s = Scratch(CPU, 96)
        with self.assertRaises(ValueError):
            distinct(s.stage, s.stage[1:])
        with s.enter(2, False):
            with self.assertRaises(ValueError):
                with s.enter(1, False):
                    pass
        s.sparse[0, 0] = 1.0
        with self.assertRaises(ValueError):
            s.finish(1, 0)
        with self.assertRaises(ValueError):
            with s.enter(1, False):
                pass

    def test_reverse_reuse_and_stale_target(self):
        # Only the log probability and original target are saved for this VJP.
        room = Scratch(CPU, 96)
        x = torch.ones((64, 96), dtype=torch.bfloat16, requires_grad=True)
        y = torch.ones(64, dtype=torch.long)
        cost = _Loss.apply(x, y, room)
        y[0] = 2
        with self.assertRaises(RuntimeError):
            cost.sum().backward()
        head = Head(CPU)
        sample = head.sample(64, 10)
        bad = list(sample)
        bad[1] = torch.full_like(sample[1], 96)
        with self.assertRaises(ValueError):
            segment(head, bad, "scratch")
        bad[1].fill_(-100)
        with self.assertRaises(ValueError):
            segment(head, bad, "scratch")
        self.assertFalse(head._in_row)
        self.assertIsNone(head._lease)
        segment(head, sample, "scratch")

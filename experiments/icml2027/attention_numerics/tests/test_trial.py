"""Exercise every attention shape using the generated model and fresh sessions."""

from unittest import TestCase

import torch

from confirmation_training.binding import bind
from incremental_time import run as timing
from read_incremental.tests.test_session import student, tiny, ids
from read_incremental import Session as Incremental
from read_time_131 import Session as Original
from attention_numerics.run import assess

tap = timing.tap


def generated(net, kind, x, y, *, trace, repeat):
    def make(cls):
        return lambda model, seq, k: tiny(cls, model, seq, k)

    f = bind(timing.run_one, Incremental=make(Incremental), Original=make(Original),
             tap=tap, PREFIX=512, CONFIG={"D": (512, 2)}, audit_scratch=None)
    return f(net, kind, x, y, trace=trace, repeat=repeat)


class TestComparison(TestCase):
    def test_shapes(self):
        x = ids(512)
        net = student()
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            output = assess(net, x, x[48:112], True, execute=generated)
        self.assertEqual(set(output), {"incremental", "keys", "queries", "both"})
        self.assertEqual(len({v["intact"] for v in output.values()}), 1)
        for item in output.values():
            self.assertEqual(sum(item["first"].values()), 64)
            self.assertEqual(item["scores"]["greedy_changes"], 0)
            self.assertEqual(item["calls"]["body_positions_per_layer"], 64)
        self.assertFalse(any(m._forward_hooks for m in net.modules()))

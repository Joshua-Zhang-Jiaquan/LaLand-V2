"""No GPU, external files or process group required for the local contracts."""

from contextlib import ExitStack
import unittest

import torch

from architecture import Model
from projection_grad import candidate as pad
from route_replay.runtime import Research as Plan
from stream_cast import candidate as cast, replay
from stream_combo import runtime, study


class Lifecycle(unittest.TestCase):
    def model(self, typ):
        cfg, _, _ = study.setup("diffusion")
        return typ(cfg).train()

    def test_resolution(self):
        for typ in (runtime.PlanCast, runtime.PlanPad):
            chain = typ.__mro__
            self.assertLess(chain.index(Plan), chain.index(cast.Research))
            self.assertLess(chain.index(cast.Research), chain.index(Model))
            self.assertIs(typ.prepare, Plan.prepare)
            self.assertIs(typ.forward, Plan.forward)
            self.assertIs(typ.one_row, cast.Research.one_row)
        self.assertIs(runtime.PlanPad._ce, pad.Research._ce)
        self.assertIs(runtime.PlanCast._ce, cast.Research._ce)

    def test_nested_rejected(self):
        for typ in (runtime.PlanCast, runtime.PlanPad):
            m = self.model(typ)
            for begin in (m.one_row, m.route_row):
                with self.assertRaises(ValueError), m.route_row(), m.one_row(), begin():
                    self.fail("accepted duplicate resource")
                runtime.closed(m)

    def test_missing_backward(self):
        for typ in (runtime.PlanCast, runtime.PlanPad):
            m = self.model(typ)
            args = replay.sample(m.cfg, 271, False)
            with (
                self.assertRaises(ValueError),
                m.route_row(),
                m.one_row(),
                torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
            ):
                m(*args, segment=64, group=2)
            runtime.closed(m)

    def test_cleanup_after_backward_failure(self):
        for typ in (runtime.PlanCast, runtime.PlanPad):
            m = self.model(typ)
            args = replay.sample(m.cfg, 271, False)
            master = m.table.weight
            before = len(master._backward_hooks or {})
            with self.assertRaisesRegex(RuntimeError, "interrupt"), ExitStack() as casts:
                with m.route_row():
                    casts.enter_context(m.one_row())
                    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                        z = m(*args, segment=64, group=2)[0]

                    def stop(grad):
                        raise RuntimeError("interrupt")

                    z.register_hook(stop)
                    z.sum().backward()
            self.assertEqual(len(master._backward_hooks or {}), before)
            runtime.closed(m)

    def test_unrelated_decoder(self):
        with self.assertRaises(ValueError):
            study.setup("unknown")

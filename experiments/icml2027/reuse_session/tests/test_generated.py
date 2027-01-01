"""Generated CPU cuts and local accumulation. No process group or data files."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch

from generated_device.build import Machine, _models
from generated_step.rows import FIRST, LAST, Generated
from reuse_session import Session, _compare
from state_device import row_scope
from state_loop import recipe
from stream_cast.replay import exact, gradients
from training import train
from training.targets import Targets

CPU = torch.device("cpu")


def fixture(saved=None):
    teacher, net = _models(CPU, True)
    opt = train.optimizer(net, False)
    if saved is not None:
        net.load_state_dict(saved[0])
        opt.load_state_dict(deepcopy(saved[1]))
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    ddp = SimpleNamespace(module=net, process_group=group)
    return Machine(ddp, opt, teacher, "generated", {"count": int(saved is not None)}, True)


class Local(Session):
    """Only simulate the local rank. The distributed wrappers exercise the two real updates."""

    def _call(self, fn, machine, args, kwargs):
        net, opt = machine.ddp.module, machine.opt
        data = Generated(FIRST + self._offset + self._completed, tiny=True)
        cfg = SimpleNamespace(**dict(recipe.design("D2", LAST), stream={"256": [64, 2], "288": [64, 2]}))
        batch = train.Batch.from_rows(data.rows, 256)
        targets = self._targets(net.cfg, machine.teacher, None)
        opt.zero_grad(set_to_none=True)
        values = []
        with self._decoder.active():
            for member in (0, 2):
                rows, linked, seeds = net._candidate.inputs(data, 0, [member], data.step, CPU, cfg)
                options = targets(data, [member], rows, seeds)
                with row_scope(net):
                    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                        out = net(*rows, segment=64, group=2, **options)
                        loss, stats = train.combine(out, linked, batch, cfg, 2)
                    loss.backward()
                values.append((options["teacher"], loss.detach(), stats, deepcopy(gradients(net))))
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        return values, norm, gradients(net), net.state_dict(), opt.state_dict()


class TinyTests(unittest.TestCase):
    def test_cut_gradients_and_restart(self):
        a, b = fixture(), fixture()
        s = Local(a, enhanced=False, audit=True)
        t = Local(b, enhanced=True, audit=True)
        self.addCleanup(s.close)
        self.addCleanup(t.close)
        self.assertEqual(s.check(0), t.check(0))
        exact(s.update(None, a), t.update(None, b), "first update")
        self.assertEqual(s.check(1)["refreshes"], 0)
        self.assertEqual(t.check(1)["refreshes"], 32)
        self.assertEqual(t.check(1)["audited"], 2)
        restored = fixture((b.ddp.module.state_dict(), b.opt.state_dict()))
        r = Local(restored, enhanced=True, audit=True)
        self.addCleanup(r.close)
        self.assertEqual(r.check(0)["rows"], 0)
        expected = s.update(None, a)
        exact(expected, t.update(None, b), "second update")
        exact(expected, r.update(None, restored), "restored update")
        self.assertEqual(r.check(1)["audited"], 2)
        self.assertEqual(t.check(2)["refreshes"], 64)
        for m in (a, b, restored):
            self.assertTrue({"one_row", "denoise", "prepare"}.isdisjoint(vars(m.ddp.module)))
        self.assertIs(train.Targets, Targets)

    def test_timed_has_no_second_target(self):
        m = fixture()
        s = Local(m, enhanced=True, audit=False)
        self.addCleanup(s.close)
        s.update(None, m)
        self.assertEqual(s.check(1)["audited"], 0)
        self.assertEqual(s.check(1)["teacher_rows"], 2)
        self.assertEqual(s.check(1)["teacher_replays"], 0)

    def test_wrong_source_dropped(self):
        m = fixture()
        s = Session(m, enhanced=False, audit=True)
        with self.assertRaisesRegex(ValueError, "unexpected update"):
            s.update(lambda: None, m)
        s.close()
        with self.assertRaises(ValueError):
            s.check(0)

    def test_comparison_checks_bytes_and_ownership(self):
        x = torch.zeros(1, 2, 8)
        _compare(x, x.clone())
        for invalid in (x.view_as(x), -x, x.bfloat16(), x+1, x.clone().requires_grad_()):
            with self.assertRaises(ValueError):
                _compare(x, invalid)
        x.fill_(float("inf"))
        with self.assertRaises(ValueError):
            _compare(x, x.clone())

    def test_teacher_or_rng_drift(self):
        for change in ("teacher", "rng"):
            with torch.random.fork_rng(devices=[]):
                m = fixture()
                s = Session(m, enhanced=True, audit=True)
                self.addCleanup(s.close)
                if change == "teacher":
                    next(m.teacher.parameters()).add_(0)
                else:
                    torch.rand(1)
                with self.assertRaises(ValueError):
                    s.check(0)
                s.close()

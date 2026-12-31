"""Generated, single-process checks of the Gloo adapter. No process groups."""

from types import SimpleNamespace
from unittest import TestCase

import torch

from confirmation_training.binding import bind
from state_device import Candidate, distributed as trial, row_scope
from state_speed.tests.test_speed import fixture
from stream_cast.replay import exact
from training import objective

native = trial._native
CPU = torch.device("cpu")


def local(net, **kwargs):
    return SimpleNamespace(module=net)


build = bind(native.build, fixed_ddp=local)
candidate = bind(trial._machine, _build=build)
restore = bind(trial._restore, _machine=candidate)


def settings(arm, width):
    cfg = native.recipe.Recipe(**native.recipe.design(arm))
    return SimpleNamespace(**dict(vars(cfg), stream={str(width): [64, 2]}))


class Restart(TestCase):
    def test_guards(self):
        request = Candidate(arm="P1", width=256, size="tiny", device=CPU, mode="cpu_mirror")
        update, bridge = trial._adapter(request, 1)
        dense = update.__globals__["train"].inputs
        self.assertIs(update.__globals__["row_scope"], row_scope)
        self.assertIs(native.update.__globals__["row_scope"], native.row_scope)
        self.assertIsNot(update.__globals__["train"], native.train)
        data = native.Generated(1)
        cfg = settings("P1", 256)
        for change in (
            dict(stream={"256": [64, 2], "288": [64, 2]}),
            dict(stream={"288": [64, 2]}),
            dict(stream={"256": [64, 2.0]}),
            dict(state_weight=0.0),
            dict(seed=43),
        ):
            with self.assertRaisesRegex(ValueError, "changed generated"):
                dense(data, 0, [0], 1, CPU, SimpleNamespace(**dict(vars(cfg), **change)))
        self.assertIsNone(bridge.pending)
        with self.assertRaisesRegex(ValueError, "wrong generated cursor"):
            trial._adapter(request, 2)
        for width, saved in ((288, None), (256, b"unexpected"), (131072, None)):
            with self.assertRaisesRegex(ValueError, "wrong restart"):
                candidate("P1", width, saved)

    def step(self, machine, step, sample):
        net, opt = machine[0].module, machine[1]
        data, teacher = sample
        width = data.ids.size(1)
        cfg = settings("D2", width)
        batch = objective.Batch.from_rows(data.rows, width)
        lr = native.recipe.Recipe(**native.recipe.design("D2")).lr(step, step * 524288)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        read, scope = objective.inputs, native.row_scope
        planned = hasattr(net, "_candidate")
        if planned:
            update, bridge = trial._adapter(net._candidate, step)
            scope = update.__globals__["row_scope"]
            dense = update.__globals__["train"].inputs

            def checked(*args):
                result = dense(*args)
                exact(result, objective.inputs(*args), "dense coverage")
                return result

            read = bridge.connect(native.train.backward, inputs=checked).__globals__["inputs"]
        totals = []
        for i in range(4):
            row, linked, seeds = read(data, 0, [i], step, CPU, cfg)
            with scope(net):
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                    output = net(*row, segment=64, group=2, seeds=seeds, teacher=teacher[i : i + 1])
                    loss, record = objective.combine(output, linked, batch, cfg, 1)
                loss.backward()
                totals.append(record)
        if planned:
            self.assertEqual(bridge.used, 4)
            self.assertIsNone(bridge.pending)
            self.assertEqual(cfg.stream, {str(width): [64, 2]})
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        return totals, norm, native.state(net, opt, step, True)

    def test_own_and_native_reload(self):
        self.assertEqual(torch.get_num_threads(), 1)
        first, second = fixture(1), fixture(2)
        baseline, mirror = build("D2", "native"), candidate("D2", 256)
        x, y = (self.step(machine, 1, first) for machine in (baseline, mirror))
        exact(x, y, "first update")
        checkpoints = list(map(trial._snapshot, (mirror, baseline)))
        target = self.step(baseline, 2, second)
        for payload in checkpoints:
            fresh, opt = restore("D2", payload, x[2])
            self.assertIsNot(fresh.module, mirror[0].module)
            self.assertEqual(fresh.module._candidate.width, 288)
            self.assertEqual(mirror[0].module._candidate.width, 256)
            actual = self.step((fresh, opt), 2, second)
            exact(target, actual, "restored second update")

        # A cursor-correct checkpoint with changed moments must fail before use.
        moments = next(iter(mirror[1].state.values()))
        moments["exp_avg"].add_(0.5)
        with self.assertRaisesRegex(ValueError, "checkpoint restore"):
            restore("D2", trial._snapshot(mirror), x[2])

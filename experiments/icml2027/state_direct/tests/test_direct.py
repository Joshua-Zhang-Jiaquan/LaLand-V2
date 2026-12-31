"""Single-process generated comparisons. The two rank slices run serially."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

import torch

import state_direct
import state_speed
from confirmation_training.binding import bind
from state_direct import distributed, probe
from state_loop import model, recipe
from state_speed.tests.test_speed import fixture
from stream_cast.replay import adam, exact, gradients
from training import objective
from training.train import optimizer


def student(arm, direct, tiled=False):
    make = state_speed.make
    if tiled:
        # Change only the tiny CE tile via private copies of the factories.
        def preset(arm, size):
            return replace(model.preset(arm, size), ce_chunk=13)

        tiny = SimpleNamespace(ARMS=model.ARMS, make=bind(model.make, preset=preset))
        make = bind(make, _build=bind(state_speed._build, model=tiny))
    if direct:
        make = bind(state_direct.make, state_speed=SimpleNamespace(make=make))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        return make(arm)


class Paired(TestCase):
    def setUp(self):
        self.assertEqual(torch.get_num_threads(), 1)

    def update(self, net, direct, cfg, data, teacher):
        opt = optimizer(net, False)
        for group in opt.param_groups:
            group["lr"] = cfg.lr(1, 524288)
        batch = objective.Batch.from_rows(data.rows, teacher.size(1))
        self.assertEqual((batch.size, batch.plain, batch.labels), (4, 3, 11))
        records = []
        scope = state_direct.row_scope if direct else state_speed.row_scope
        # Match local accumulation order. Average the two complete contributions
        # here, with no distributed runtime or optimizer step between ranks.
        for rank in (0, 1):
            opt.zero_grad(set_to_none=True)
            for members in objective.placements(data.rows, rank, 2, False):
                (i,) = members
                args, linked, seeds = objective.inputs(
                    data, 0, members, 1, torch.device("cpu"), cfg
                )
                self.assertEqual(linked.item(), i == data.linked)
                cuts = [int(x.sum().item()) for x in args[-1].flatten().split(64)]
                self.assertEqual(sum(cuts), 11 if linked.item() else batch.width)
                with scope(net) as counts:
                    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                        out = net(
                            *args, teacher=teacher[i : i + 1], group=2, segment=64, seeds=seeds
                        )
                        loss, stats = objective.combine(out, linked, batch, cfg, 2)
                    loss.backward()
                tile = net.cfg.ce_chunk
                self.assertEqual(counts.forward, sum(max(1, (k + tile - 1) // tile) for k in cuts))
                self.assertIsNone(net._lease)
                self.assertEqual(counts.casts, 1)
                self.assertGreater(out[-1].detach().item(), 0.0)
                records.append(
                    ([v.detach() for v in (*out, loss, stats)], deepcopy(gradients(net)))
                )
            if rank == 0:
                first = records[-1][-1]
        for name, p in net.named_parameters():
            if p.requires_grad:
                p.grad.add_(first[name]).mul_(0.5)
        before = deepcopy(gradients(net))
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        if batch.width == 288:
            self.assertGreater(norm.item(), 1.0)
            self.assertFalse(torch.equal(net.table.weight.grad, before["table.weight"]))
        start = net.table.weight.detach().clone()
        opt.step()
        self.assertFalse(torch.equal(start, net.table.weight))
        return records, before, norm, gradients(net), net.state_dict(), adam(net, opt, 1)

    def test_gradients_and_adam(self):
        for tiled in (False, True):
            data, targets = fixture(1 if tiled else 2)
            preserved = targets.clone()
            for arm in ("D2",) if tiled else model.ARMS:
                with self.subTest(arm=arm, tiled=tiled):
                    cfg = recipe.Recipe(**recipe.design(arm))
                    base, direct = [student(arm, d, tiled) for d in (False, True)]
                    self.assertIs(type(base), type(direct))
                    self.assertIsNot(base._ce.__func__, direct._ce.__func__)
                    self.assertEqual(base.cfg, direct.cfg)
                    exact(base.state_dict(), direct.state_dict(), "initial student")
                    exact(dict(base.named_buffers()), dict(direct.named_buffers()), "basis")
                    control = self.update(base, False, cfg, data, targets)
                    trial = self.update(direct, True, cfg, data, targets)
                    exact(
                        control,
                        trial,
                        "outputs, local and averaged grads, clip, weights and moments",
                    )
                    exact(preserved, targets, "teacher targets")
                    self.assertEqual(direct.witness["backward"], 64 if tiled else 20)

    def test_counts(self):
        work = probe.compare()
        for row in ("linked", "plain"):
            base, trial = [work[k][row] for k in ("state_speed", "state_direct")]
            self.assertEqual((base["projections"], trial["direct"]), (5, 5))
            self.assertEqual((base["result_bytes"], trial["result_bytes"]), (62720, 32000))

    def test_boundaries_and_adapter(self):
        with self.assertRaises(ValueError):
            state_direct.make("P2", "200m")
        with self.assertRaises(ValueError):
            state_direct.make("H2")
        factory = distributed._build.__globals__["make"]
        native, direct = [factory("P2", mode, "tiny") for mode in ("native", "both")]
        self.assertIs(direct._ce.__func__, state_direct._ce)
        self.assertFalse(hasattr(native, "witness"))
        self.assertIs(distributed._run.__globals__["update"], distributed._update)
        with (
            self.assertRaisesRegex(ValueError, "direct CPU"),
            state_direct.row_scope(state_speed.make("D2")),
        ):
            pass
        with self.assertRaisesRegex(ValueError, "aligned features"), state_direct.row_scope(direct):
            direct._ce(torch.zeros(1, direct.cfg.d_model), torch.tensor([0]))
        self.assertIsNone(direct._lease)
        self.assertFalse(direct.witness)

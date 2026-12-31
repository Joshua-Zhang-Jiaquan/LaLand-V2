"""Single-thread generated comparisons. No process groups or checkpoint archives."""

from contextlib import nullcontext
from copy import deepcopy
from unittest import TestCase

import torch
from architecture import build_model, corruption, extract_teacher, network, preset
from outer_ddp.worker import Generated
from state_loop import model, recipe
from stream_cast.replay import adam, exact, gradients
from stream_c4.audit import Audit
from stream_outer.audit import _measure
import stream_state
from training import objective
from training.train import optimizer

from state_speed import distributed, make, observe, row_scope


def machine(arm, variant):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        if variant in ("native", "both"):
            return stream_state.make(arm, variant)
        return make(arm, bypass=variant == "direct")


def fixture(step):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(173)
        teacher = build_model(preset("tiny")).eval().requires_grad_(False)
        data = Generated(step)
        data.mask = data.mask.bool()
        if step == 2:
            data.ids.reshape(4, -1, 8)[:, :, 1:] = 44
        return data, extract_teacher(teacher, data.ids)


def transaction(net, cfg, inputs):
    data, target = inputs
    n = data.ids.size(1)
    batch = objective.Batch.from_rows(data.rows, n)
    opt = optimizer(net, False)
    for group in opt.param_groups:
        group["lr"] = cfg.lr(1, 524288)
    records = []
    # Preserve the native serial schedule, calling backward before the next row.
    for members in objective.placements(data.rows, 0, 1, False):
        (i,) = members
        row, linked, seeds = objective.inputs(data, 0, members, 1, torch.device("cpu"), cfg)
        with row_scope(net) as counts:
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                out = net(*row, teacher=target[i : i + 1], group=2, segment=64, seeds=seeds)
                loss, chunk = objective.combine(out, linked, batch, cfg, 1)
            loss.backward()
        assert all(v.dtype == torch.float32 for v in out) and out[-1].detach().item() > 0
        if counts is not None:
            assert counts.casts == counts.backward == 1 and net._lease is None
        records.append(([v.detach() for v in (*out, loss, chunk)], deepcopy(gradients(net))))
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return records, norm, gradients(net), net.state_dict(), adam(net, opt, 1)


class Parity(TestCase):
    def test_serial_update(self):
        self.assertEqual(torch.get_num_threads(), 1)
        fixtures = {i: fixture(i) for i in (1, 2)}
        for arm in model.ARMS:
            with self.subTest(arm=arm):
                cfg = recipe.Recipe(**recipe.design(arm))
                inputs = fixtures[int(arm[-1])]
                target = inputs[1].clone()
                reference = machine(arm, "native")
                candidate = machine(arm, "direct")
                self.assertEqual(reference.cfg, candidate.cfg)
                self.assertIs(type(candidate.refiner), model.StateReader)
                self.assertIs(type(candidate).prepare, type(reference).prepare)
                self.assertIs(type(candidate)._segment, stream_state.CLASSES["both"]._segment)
                exact(reference.state_dict(), candidate.state_dict(), "initial parameters")
                exact(dict(reference.named_buffers()), dict(candidate.named_buffers()), "basis")
                control = transaction(reference, cfg, inputs)
                tested = transaction(candidate, cfg, inputs)
                exact(control, tested, "row outputs, gradients, clipping, weights and optimizer")
                if arm.endswith("2"):
                    self.assertGreater(tested[1].item(), 1.0)
                exact(target, inputs[1], "unchanged teacher")

    def test_groups_and_measured_work(self):
        self.assertEqual(torch.get_num_threads(), 1)
        data, targets = fixture(2)
        ids = data.ids[:1]
        row = (ids, *corruption(ids, data.mask[:1], 42, decoder="ar"))
        self.assertEqual([int(s.sum()) for s in row[-1].flatten().split(64)], [0, 4, 4, 0, 3])
        teacher = targets[:1].requires_grad_()
        for mode in ("native", "both", "nested", "direct"):
            net = machine("D2", mode)
            recorder = Audit(net)
            watch = observe(net) if mode in ("nested", "direct") else nullcontext()
            with watch as trace, row_scope(net), _measure(net, recorder):
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                    out = net(*row, teacher=teacher, group=2, segment=64, seeds=[42])
                    loss = out[0].sum() / 11 + 0.01 * out[3].sum()
                recorder.backward = True
                loss.backward()
            self.assertIsNone(teacher.grad)
            work = tuple(c["matrix"] for c in recorder.ops)
            if __name__ == "__main__":
                print(mode, "casts", recorder.calls, "matrix FLOPs", work)
            result = ([v.detach() for v in out], gradients(net))
            if mode == "native":
                original = result
                native_work = work
                continue
            exact(original, result, mode)
            self.assertEqual(recorder.calls, [1, 0])
            self.assertEqual(work[0], native_work[0])
            if mode == "both":
                nested_work = work
                continue
            self.assertIsNone(net._trace)
            self.assertEqual(trace.groups, [0, 128, 256])
            self.assertEqual(trace.registered, [0, 64, 128, 192, 256])
            self.assertEqual(trace.forward, trace.registered)
            self.assertCountEqual(trace.backward, trace.forward)
            if mode == "nested":
                self.assertEqual(work, nested_work)
                self.assertCountEqual(trace.group_replay, trace.groups)
                self.assertTrue(trace.nested)
            else:
                self.assertFalse(trace.group_replay or trace.rebuilt or trace.nested)
                self.assertLess(work[1], nested_work[1])
                self.assertLess(work[1], native_work[1])

    def test_guards_and_cleanup(self):
        for options in (dict(arm="F2"), dict(arm="D2", size="1b"), dict(arm="D2", bypass=1)):
            with self.assertRaises(ValueError):
                make(**options)
        net = machine("P2", "direct")
        data, teacher = fixture(1)
        x = data.ids[:1]
        row = (x, *corruption(x, data.mask[:1], 42, decoder="ar"))
        args = dict(teacher=teacher[:1], segment=64, group=2, seeds=[42])
        original = network.stream_checkpoint
        with self.assertRaises(ValueError):
            net(*row, **args)
        for invalid in (
            dict(teacher=None),
            dict(group=4),
            dict(ck=False),
            dict(policy=(1, 16, 0)),
            dict(teacher=teacher[:1, :64]),
            dict(evidence=teacher),
        ):
            with self.assertRaises(ValueError), observe(net), row_scope(net):
                net(*row, **dict(args, **invalid))
            self.assertIsNone(net._trace)
            self.assertIsNone(net._lease)
        with self.assertRaisesRegex(ValueError, "missing streamed"), row_scope(net):
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                net(*row, **args)
            lease = net._lease
        self.assertIsNone(lease.payload)
        self.assertIsNone(net._lease)
        self.assertIs(original, network.stream_checkpoint)

    def test_adapter_without_launch(self):
        # Validate private factory binding and the reference check, never run DDP.
        native = machine("D1", "native")
        factory = distributed._build.__globals__["make"]
        self.assertIs(type(factory("D1", "native", "tiny")), type(native))
        self.assertIs(type(factory("D1", "both", "tiny")), type(machine("D1", "direct")))
        result = distributed.review.verify()["students"]["D1"]
        result["modes"] = {key: result["modes"][key] for key in ("native", "both")}
        checked = distributed._compare("D1", result)
        self.assertIn("state_speed", checked["modes"])
        result["modes"]["both"]["updates"][1] = "f" * 64
        with self.assertRaises(ValueError):
            distributed._compare("D1", result)


if __name__ == "__main__":
    Parity("test_groups_and_measured_work").test_groups_and_measured_work()

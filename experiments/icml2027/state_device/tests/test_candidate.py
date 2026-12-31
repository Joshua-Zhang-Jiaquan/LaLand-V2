"""Single-process generated CPU tests. CUDA guard tests use metadata and stubs."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from confirmation_training.binding import bind
from projection_grad.candidate import _CastAndPad
from state_device import Candidate, row_scope, vocabulary
from state_joint import audit
from state_loop import model
import state_scale as scale
from stream_cast.replay import exact

CPU = torch.device("cpu")


def mirror(arm="D2", width=288):
    return Candidate(arm=arm, size="tiny", width=width, device=CPU, mode="cpu_mirror")


class Paired(TestCase):
    def test_tiny_replay(self):
        self.assertEqual(torch.get_num_threads(), 1)
        samples = (audit.fixture(1), audit.fixture(2))
        control = bind(audit.machine, make=scale.make)
        baseline = bind(
            audit._step, _row=bind(audit._row, inputs=scale.inputs, row_scope=scale.row_scope)
        )
        for arm in model.ARMS:
            with self.subTest(arm=arm):
                cfg = audit.settings(arm)
                for step, sample in enumerate(samples, 1):
                    request = mirror(arm, sample[1].size(1))
                    trial = bind(audit.machine, make=lambda _arm: request.make())
                    tested = bind(
                        audit._step,
                        _row=bind(audit._row, inputs=request.inputs, row_scope=row_scope),
                    )
                    if step == 1:
                        pairs = [factory(arm, True) for factory in (control, trial)]
                    else:
                        pairs = [
                            bind(audit.reference.restore, machine=factory)(*pair, arm, True)
                            for pair, factory in zip(pairs, (control, trial), strict=True)
                        ]
                    exact(*map(audit._registration, pairs), "registration")
                    exact(*(net.state_dict() for net, _ in pairs), "weights")
                    exact(*(dict(net.named_buffers()) for net, _ in pairs), "teacher basis")
                    meters = [audit.CounterMode(net.cfg) for net, _ in pairs]
                    before = sample[1].clone()
                    a, b = [
                        run(pair, True, meter, cfg, sample, step)
                        for run, pair, meter in zip((baseline, tested), pairs, meters, strict=True)
                    ]
                    exact(a, b, "inputs, normalized losses, replay, gradients, clipping and AdamW")
                    exact(before, sample[1], "teacher mutation")
                    self.assertEqual(meters[0].calls, meters[1].calls)
                    self.assertEqual(
                        pairs[1][0].witness,
                        Counter(backward=(15, 18)[step - 1], empty=step, empty_replay=step),
                    )

    def test_fresh_derivatives(self):
        full = torch.zeros(100, 16, requires_grad=True)
        payload = full[:96].detach().bfloat16()
        grad = torch.arange(96 * 16, dtype=torch.bfloat16).reshape(16, 96).T
        grad[0, 0] = -0.0
        counts = Counter()
        results = []
        for edge in (_CastAndPad, vocabulary._Table, vocabulary._Table):
            table = edge.apply(full.view_as(full), payload, counts)
            self.assertEqual(table.data_ptr(), payload.data_ptr())
            (out,) = torch.autograd.grad(table, full, grad)
            results.append(out)
        self.assertEqual(counts["backward"], 3)
        self.assertNotEqual(results[1].data_ptr(), results[2].data_ptr())
        for result in results[1:]:
            exact(results[0], result, "FP32 table derivative")
        with self.assertRaises(ValueError):
            vocabulary._Table.apply(full, payload.requires_grad_(), counts)


class Guards(TestCase):
    def test_static_requests(self):
        base = mirror()
        for bad in (
            dict(device=torch.device("cpu:0")),
            dict(device=torch.device("meta")),
            dict(device=torch.device("cuda")),
            dict(device=torch.device("cuda:0")),
            dict(mode="cuda_bf16"),
            dict(mode="train"),
            dict(size="200m"),
            dict(arm="F2"),
            dict(width=131072),
        ):
            with self.assertRaises(ValueError):
                replace(base, **bad)
        cuda = replace(
            base, width=131072, size="200m", mode="cuda_bf16", device=torch.device("cuda:0")
        )
        for bad in (
            dict(device=CPU),
            dict(device=torch.device("cuda")),
            dict(size="tiny"),
            dict(width=65536),
        ):
            with self.assertRaises(ValueError):
                replace(cuda, **bad)
        with (
            patch.object(torch.cuda, "is_initialized", return_value=False),
            patch.object(scale, "make", side_effect=AssertionError()),
        ):
            with self.assertRaisesRegex(ValueError, "initialize"):
                cuda.make()

    def test_hardware_metadata(self):
        request = Candidate(
            arm="P2", size="200m", width=262144, mode="cuda_bf16", device=torch.device("cuda:1")
        )
        for name, cc, bf16 in (
            ("A100", (8, 0), True),
            ("H100", (8, 0), True),
            ("H100", (9, 0), False),
        ):
            stub = SimpleNamespace(
                get_default_device=lambda: CPU,
                device=torch.device,
                get_default_dtype=lambda: torch.float32,
                float32=torch.float32,
                cuda=SimpleNamespace(
                    get_device_name=lambda d: name,
                    get_device_capability=lambda d: cc,
                    is_bf16_supported=lambda *, including_emulation: bf16,
                ),
            )
            with self.assertRaisesRegex(ValueError, "native BF16"):
                bind(Candidate._ready, torch=stub, current=lambda d: None)(request)

    def test_stream_and_device(self):
        # Bind a private namespace so no CUDA API runs, even on a CPU build.
        device = torch.device("cuda:1")
        for rank, stream in ((0, 0), (1, 1)):
            runtime = SimpleNamespace(
                is_initialized=lambda: True,
                current_device=lambda: rank,
                current_stream=lambda d: stream,
                default_stream=lambda d: 0,
            )
            with self.assertRaisesRegex(ValueError, "default stream"):
                bind(vocabulary.current, torch=SimpleNamespace(cuda=runtime))(device)
        with self.assertRaisesRegex(ValueError, "wrong row device"):
            mirror().inputs(object(), 0, [0], 2, device, audit.settings("D2"))

    def test_wrong_modes_and_cleanup(self):
        request = mirror()
        net = request.make()
        bundle, targets = audit.fixture(2)
        rows, _, seeds = request.inputs(bundle, 0, [0], 2, CPU, audit.settings("D2"))
        kwargs = dict(segment=64, group=2, seeds=seeds, teacher=targets[:1])
        with self.assertRaisesRegex(ValueError, "uncached BF16"), row_scope(net):
            net(*rows, **kwargs)
        for bad in (
            dict(ck=False),
            dict(policy=(1, 64, 0)),
            dict(group=4),
            dict(teacher=targets[:1, :-1]),
            dict(seeds=[0]),
        ):
            with (
                self.assertRaises(ValueError),
                row_scope(net),
                torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
            ):
                net(*rows, **dict(kwargs, **bad))
            self.assertFalse(net._in_row)
            self.assertIsNone(net._lease)
        # Replace only metadata, never create a device tensor.
        plan = rows[-1]
        foreign = replace(
            plan, row=replace(plan.row, index=SimpleNamespace(device=torch.device("cuda:1")))
        )
        with (
            self.assertRaisesRegex(ValueError, "tensor devices"),
            row_scope(net),
            torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
        ):
            net(*rows[:3], foreign, **kwargs)
        rows[-1].row.index.add_(1)
        with (
            self.assertRaisesRegex(ValueError, "changed weights"),
            row_scope(net),
            torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
        ):
            net(*rows, **kwargs)
        with self.assertRaisesRegex(ValueError, "device candidate"), row_scope(scale.make("P1")):
            pass

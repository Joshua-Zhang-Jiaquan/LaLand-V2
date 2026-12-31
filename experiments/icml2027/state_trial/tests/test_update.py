"""CPU-only math. The small peers and clocks below are deliberately simulated."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest import TestCase

import torch
from architecture import build_model, preset
from confirmation_training.binding import bind
from outer_ddp.worker import Generated
from state_device import Candidate, row_scope
from state_loop import model, recipe
from state_observe import Clock, teacher_hash
from state_trial.update import _step
from state_trial import _optimizer
import state_measure as m
from stream_outer.audit import _measure
from stream_update.adapter import CpuAutocast
from stream_update.state import fingerprint, state
from training import train

CPU = torch.device("cpu")


class Local(torch.nn.Module):
    def __init__(self, student):
        super().__init__()
        self.module = student
        self.require_backward_grad_sync = True
        self.calls = []

    @contextmanager
    def no_sync(self):
        self.require_backward_grad_sync = False
        try:
            yield
        finally:
            self.require_backward_grad_sync = True

    def forward(self, *args, **kwargs):
        self.calls.append(
            (
                self.require_backward_grad_sync,
                kwargs["seeds"][0],
                fingerprint({"teacher": kwargs["teacher"]}),
            )
        )
        return self.module(*args, **kwargs)


def experiment(arm, variant, step, teacher):
    data = Generated(step)
    data.mask = data.mask.bool()
    n = data.ids.shape[1]
    cfg = recipe.Recipe(**recipe.design(arm))
    cfg = SimpleNamespace(
        **dict(vars(cfg), stream={str(w): [64, 2] for w in (256, 288)}, lr=cfg.lr)
    )
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        student = (
            model.make(arm, "tiny")
            if not variant
            else Candidate(arm=arm, size="tiny", width=n, device=CPU, mode="cpu_mirror").make()
        )
    opt = train.optimizer(student, False)
    for group in opt.param_groups:
        group["lr"] = cfg.lr(step, step * 524288)
    return (
        Local(student),
        opt,
        data,
        0,
        n,
        4,
        step,
        CPU,
        cfg,
        train.Targets(student.cfg, teacher, None),
    )


def grads(net):
    return [p.grad for p in net.parameters() if p.requires_grad]


class Peer:
    """Replay an independently measured other rank at the reduction boundary."""

    ReduceOp = torch.distributed.ReduceOp

    def __init__(self, net, rank, remote=None):
        self.net, self.rank, self.remote = net, rank, remote
        self.log = []

    def get_rank(self):
        return self.rank

    def get_world_size(self):
        return 2

    def barrier(self):
        self.log.append("barrier")

    def all_reduce(self, x, op=None):
        if op is None:
            self.log.append("sum")
            if self.remote is not None:
                totals, others = self.remote
                x.add_(totals)
                for grad, other in zip(grads(self.net), others, strict=True):
                    grad.add_(other).mul_(0.5)
        else:
            if op != self.ReduceOp.MAX or x.dtype != torch.float64 or x.item() != 0.25:
                raise ValueError("expected FP64 local clock")
            self.log.append("max")
            x.fill_(0.375)


def peer(args, rank):
    net, _, data, start, n, _, step, device, cfg, extra = args
    run = bind(train.backward, dist=Peer(net, rank), torch=CpuAutocast())
    batch = train.Batch.from_rows(data.rows, n)
    totals = run(net, data, start, data.rows, step, batch, device, cfg, False, extra, None)
    return totals, grads(net)


class Capture:
    def __init__(self, log):
        self.log = log
        self.rows = []

    @contextmanager
    def row(self, net, members, rows, linked, seeds, hidden):
        self.log.append("row")
        sync = net.require_backward_grad_sync
        with row_scope(net.module) if hasattr(net.module, "_candidate") else nullcontext():
            yield
            if sync != net.require_backward_grad_sync or any(g is None for g in grads(net)):
                raise ValueError("incomplete backward or misplaced synchronization")
            self.rows.append(
                (sync, members[0], bool(linked.item()), fingerprint({"teacher": hidden}))
            )


def run(args, remote, rank, trace=None):
    net, opt = args[:2]
    dist = Peer(net, rank, remote)
    capture = Capture(dist.log)
    clock = Clock(monotonic_ns=iter([0, 100, 250000100, 400000100]).__next__, unix_ns=lambda: 1)
    metrics, seconds, mark = _step(
        *args,
        trace,
        capture=capture,
        clock=clock,
        reset=lambda: dist.log.append("reset"),
        synchronize=lambda: dist.log.append("sync"),
        dist=dist,
        torch_api=CpuAutocast(),
    )
    return metrics, seconds, mark, capture


class TestUpdate(TestCase):
    @classmethod
    def setUpClass(cls):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(173)
            cls.teacher = build_model(preset("tiny")).eval().requires_grad_(False)

    def test_original_and_alternate(self):
        before = teacher_hash(self.teacher)
        original = train.backward.__globals__.copy()
        for arm, step, rank in (("P2", 1, 1), ("D2", 2, 0), ("D1", 1, 0), ("P1", 2, 1)):
            with self.subTest(arm=arm):

                def make(variant=False):
                    return experiment(arm, variant, step, self.teacher)

                other = peer(make(), 1 - rank)
                reference = make()
                net, opt = reference[:2]
                dist = Peer(net, rank, other)
                native = bind(
                    train.update,
                    dist=dist,
                    backward=bind(train.backward, dist=dist, torch=CpuAutocast()),
                    time=SimpleNamespace(monotonic=iter([1, 1.25]).__next__),
                )
                expected = native(*reference)
                expected_state = state(net.module, opt, 1, True)
                self.assertEqual(expected["answer_count"], 11)
                self.assertGreater(expected["state_loss"], 0)
                for candidate in (False, True):
                    args = make(candidate)
                    student, adam = args[:2]
                    trace = train.execution.Trace(CPU) if arm == "D2" else None
                    # The 64-token CPU trace reaches the short-mask constructor.
                    # Suppress dispatch for its Tensor subclass factory alone.
                    with _measure(student.module, nullcontext()) if trace else nullcontext():
                        metrics, seconds, mark, capture = run(args, other, rank, trace)
                    self.assertEqual((seconds, mark), (0.25, 400000100))
                    self.assertEqual(
                        capture.log, ["barrier", "reset", "row", "row", "sum", "sync", "max"]
                    )
                    self.assertEqual(student.calls, net.calls)
                    for k, (sync, member, linked, key) in enumerate(capture.rows):
                        self.assertEqual(
                            (sync, member, linked, key),
                            (
                                bool(k),
                                rank + 2 * k,
                                args[2].linked == rank + 2 * k,
                                student.calls[k][-1],
                            ),
                        )
                    self.assertEqual(metrics, expected)
                    self.assertEqual(state(student.module, adam, 1, True), expected_state)
                    if trace:
                        self.assertEqual(
                            {k: len(v) for k, v in trace.times.items()},
                            dict(inputs=2, targets=2, forward=2, backward=2, clip=1, optimizer=1),
                        )
        self.assertEqual(before, teacher_hash(self.teacher))
        for name in ("execution", "inputs", "dist", "torch"):
            self.assertIs(train.backward.__globals__[name], original[name])

    def test_contract_settings(self):
        # Check all cutovers without building a production model or creating an allocation.
        for arm in model.ARMS:
            for width, start in m.START.items():
                cfg = recipe.Recipe(**recipe.design(arm, start + 120))
                self.assertEqual(cfg.teacher_sha256, m.TEACHER)
                self.assertEqual(cfg.stream.get(str(width), [4096, 16]), [4096, 16])
                self.assertEqual(train.STEPS[start][1:], (width, 16))
                self.assertEqual(model.preset(arm).local_window, 256)
        toy = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
        opt = train.optimizer(toy, True)
        _optimizer(toy, opt)
        opt.param_groups[1]["params"].reverse()
        with self.assertRaisesRegex(ValueError, "optimizer"):
            _optimizer(toy, opt)

    def test_abort(self):
        for failed_row, phase in ((0, "forward"), (1, "forward"), (1, "backward")):
            args = experiment("D2", True, 1, self.teacher)
            net, adam = args[:2]
            actual = net.forward

            def interrupt(_):
                raise RuntimeError("interrupted " + phase)

            def fail(*rows, **kwargs):
                out = actual(*rows, **kwargs)
                if len(net.calls) == failed_row + 1:
                    if phase == "forward":
                        interrupt(None)
                    out[0].register_hook(interrupt)
                return out

            net.forward = fail
            with self.assertRaisesRegex(RuntimeError, "interrupted " + phase):
                run(args, None, 0)
            self.assertTrue(net.require_backward_grad_sync)
            self.assertIsNone(net.module._lease)
            self.assertFalse(net.module._in_row)
            self.assertTrue(all(g is None for g in grads(net)))
            self.assertFalse(adam.state)

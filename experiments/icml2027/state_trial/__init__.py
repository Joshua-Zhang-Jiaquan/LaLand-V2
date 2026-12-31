"""Opt-in disposable state_measure updates. No worker entry point, I/O or registration."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from itertools import chain

import torch

import state_measure as m
import state_observe as obs
from state_loop import model, recipe as registered
from training import train
from vocab_qualify.protocol import check
from .order import Order
from .update import _step

__all__ = ["Trial"]


def _exchange(tag, observe, *, same=True, gather=train.gather):
    """Propagate rank-local preflight or observation errors without sharing their contents."""
    try:
        item = tag, observe()
    except Exception:
        gather(None)
        raise
    parts = gather(item)
    check(
        len(parts) == m.WORLD and all(p is not None and p[0] == tag for p in parts),
        "inconsistent rank boundaries or failed observation",
    )
    if same:
        check(all(m._same(p[1], item[1]) for p in parts), "rank disagreement")
        return item[1]
    return [p[1] for p in parts]


def _optimizer(net, opt):
    check(type(opt) is torch.optim.AdamW and len(opt.param_groups) == 2, "expected AdamW")
    for decay, group in enumerate(opt.param_groups):
        members = [p for p in net.parameters() if p.requires_grad and (p.ndim >= 2) == bool(decay)]
        check(
            group["fused"] is True
            and group["betas"] == (0.9, 0.95)
            and group["weight_decay"] == 0.1 * decay
            and group["eps"] == 1e-8
            and all(
                group.get(k) is False
                for k in ("amsgrad", "maximize", "capturable", "differentiable")
            )
            and list(map(id, members)) == list(map(id, group["params"])),
            "changed optimizer or parameter order",
        )


def _teacher(teacher, device):
    check(
        sum(p.numel() for p in teacher.parameters()) == m.FROZEN
        and all(not x.training for x in teacher.modules())
        and all(not p.requires_grad and p.grad is None for p in teacher.parameters()),
        "unexpected teacher",
    )
    tensors = list(chain(teacher.parameters(), teacher.buffers()))
    check(all(t.device == device for t in tensors), "wrong teacher device")
    return [(id(t), t._version) for t in tensors]


def _reading(device, capacity):
    free, total = torch.cuda.mem_get_info(device)
    stats = torch.cuda.memory_stats(device)
    try:
        busy = torch.cuda.utilization(device)
    except Exception:
        busy = None
    return obs.memory(stats, free=free, total=total, capacity=capacity, busy_percent=busy)


def _assemble(plan, mode, index, observed, expected):
    parts, marks = zip(*observed, strict=True)
    event = obs.assemble(plan, mode, index, list(parts), expected=expected, elapsed_ns=marks[0])
    check(
        all(
            type(ns) is int and 0 < ns < 2**63 and ns + 1 >= event["seconds"] * 1e9 for ns in marks
        ),
        "invalid rank timing",
    )
    peaks = m._peaks(
        [
            m._memory(w, d["memory"])
            for w, d in zip(event["workers"], plan["identity"]["devices"], strict=True)
        ]
    )
    check(peaks["peak_board_fraction"] < 0.99, "memory headroom exhausted")
    return event, dict(
        reserved_gib=peaks["reserved_peak_bytes"] / 2**30,
        board_gib=peaks["peak_board_estimate_bytes"] / 2**30,
        allocated_gib=peaks["allocated_peak_bytes"] / 2**30,
        peak_board_fraction=peaks["peak_board_fraction"],
        mean_board_fraction=peaks["mean_end_board_fraction"],
        mean_gpu_busy=peaks["mean_busy_fraction"],
    )


class Trial:
    """One plan slot and one rank. Both slots require separate fresh instances and clocks."""

    def __init__(
        self, plan, *, plan_pin, slot, identity, schedule, releases, clock, net, opt, recipe, extra
    ):
        check(
            train.dist.is_initialized()
            and train.dist.get_world_size() == m.WORLD
            and train.dist.get_backend() == "nccl",
            "expected eight NCCL ranks",
        )
        self.rank = train.dist.get_rank()
        self.device = torch.device("cuda", self.rank)
        self.plan = deepcopy(plan)
        self.identity = deepcopy(identity)
        self.clock, self.net, self.opt = clock, net, opt
        self.recipe, self.extra = recipe, extra
        self.schedule, self.releases = deepcopy(schedule), dict(releases)
        self.failed = False
        self._tag = (plan_pin, slot)
        _exchange("open", self._open)

    def _open(self):
        plan_pin, slot = self._tag
        check(
            self.plan["kind"] == "worker" and plan_pin == m.digest(self.plan),
            "worker plan required",
        )
        self.order = Order(self.plan, slot, self.identity)
        self.spec, self.mode = self.order.spec, self.order.mode
        c = self.spec
        check(
            obs.sampler(self.schedule) == self.plan["sampler"]
            and self.schedule[0][0].width == c["width"]
            and type(self.clock) is obs.Clock
            and self.clock.phase == "idle"
            and self.clock.previous == 0,
            "unmatched plan, sampler or clock",
        )
        check(
            type(self.recipe) is registered.Recipe
            and m._same(asdict(self.recipe), registered.design(c["arm"], c["start"] + 120))
            and self.recipe.teacher_sha256 == c["teacher"]
            and m.digest(self.recipe.fixed()) == self.identity["recipe"],
            "wrong recipe",
        )
        check(
            type(self.net) is train.DDP
            and self.net.device_ids == [self.rank]
            and self.net.process_group is train.dist.group.WORLD
            and not self.net._comm_hooks,
            "unexpected DDP wrapper",
        )
        student = self.net.module
        check(
            student.cfg == model.preset(c["arm"])
            and m.digest(asdict(student.cfg)) == self.identity["config"]
            and type(student.refiner) is model.StateReader
            and all(
                t.device == self.device and (not t.is_floating_point() or t.dtype == torch.float32)
                for t in chain(student.parameters(), student.buffers())
            ),
            "wrong student, device or precision",
        )
        if self.mode == "native":
            check(
                type(student) is model.aligned.Model
                and student.forward.__func__ is model.aligned.Model.forward
                and not hasattr(student, "_candidate"),
                "native student required",
            )
        else:
            from state_device import Candidate, _student

            check(
                _student(student)
                == Candidate(
                    arm=c["arm"],
                    width=c["width"],
                    size="200m",
                    mode="cuda_bf16",
                    device=self.device,
                ),
                "different device candidate",
            )
        check(
            type(self.extra) is train.Targets and not self.extra.labels, "teacher targets required"
        )
        self._versions = _teacher(self.extra.teacher, self.device)
        check(
            obs.teacher_hash(self.extra.teacher) == self.identity["teacher_state"],
            "wrong shared teacher",
        )
        self._student = student
        return self._tag

    @contextmanager
    def _action(self):
        check(not self.failed and self.order.next != "closed", "inactive trial")
        try:
            yield
        except BaseException:
            self.failed = True
            self.opt.zero_grad(set_to_none=True)
            raise

    def _boundary(self, name, operation, *, same=True):
        return _exchange((name, len(self.order.events), *self._tag), operation, same=same)

    def loaded(self, sha256):
        """Call immediately after checked_restore, before changing restored group settings."""

        def restored():
            check(self.order.next == "load", "unexpected load")
            _optimizer(self.net.module, self.opt)
            self.opt.zero_grad(set_to_none=True)
            step = self.spec["start"] + int(len(self.order.events) == 4)
            state, _ = obs.fingerprints(self.net.module, self.opt, step, gradients=False)
            return sha256, state

        with self._action():
            self.order.load(*self._boundary("load", restored))

    def saved(self, sha256):
        """Call with the witnessed first-credit checkpoint digest after completing its save."""
        with self._action():
            self.order.save(self._boundary("save", lambda: sha256))

    def __call__(self, net, opt, data, begin, n, b, step, device, recipe, extra=None, trace=None):
        """Same call signature as training.train.update. The caller sets the scheduled LR."""
        with self._action():

            def ready():
                nonlocal capture
                i, offset = self.order.expect(step, trace is not None)
                at = obs.Address.reviewed(data, self.releases, step=step, begin=begin)
                check(
                    at == self.schedule[offset - 1][0]
                    and type(n) is type(b) is int
                    and n == at.width
                    and b == 16
                    and device == self.device
                    and net is self.net
                    and net.module is self._student
                    and opt is self.opt
                    and extra is self.extra
                    and recipe is self.recipe
                    and m.digest(recipe.fixed()) == self.identity["recipe"]
                    and recipe.steps == self.spec["start"] + 120
                    and all(g["lr"] == recipe.lr(step, at.fields()[1]) for g in opt.param_groups)
                    and torch.is_grad_enabled()
                    and not torch.is_autocast_enabled("cuda")
                    and net.require_backward_grad_sync
                    and net.training
                    and _teacher(extra.teacher, device) == self._versions,
                    "changed training inputs, recipe or objects",
                )
                for rank, (_, labels) in enumerate(self.schedule[offset - 1][1]):
                    counts = [
                        sum(end - start for start, end in data.rows[begin + j]["answers"])
                        for j in at.members(rank)
                    ]
                    check(m._same(counts, labels), "changed global denominators")
                _optimizer(net.module, opt)
                if trace is not None:
                    check(
                        type(trace) is train.execution.Trace
                        and trace.device == device
                        and not trace.times
                        and not trace.ops
                        and not trace.mass_checks,
                        "expected fresh trace",
                    )
                capture = obs.RankUpdate(
                    self.plan,
                    identity=self.identity,
                    mode=self.mode,
                    index=i,
                    rank=self.rank,
                    address=at,
                )
                return i, offset

            capture = None
            try:
                i, offset = self._boundary("begin", ready)
                metrics, seconds, elapsed = _step(
                    net,
                    opt,
                    data,
                    begin,
                    n,
                    b,
                    step,
                    device,
                    recipe,
                    extra,
                    trace,
                    capture=capture,
                    clock=self.clock,
                    reset=lambda: torch.cuda.reset_peak_memory_stats(device),
                    synchronize=lambda: torch.cuda.synchronize(device),
                )

                def observe():
                    reading = _reading(device, self.identity["devices"][self.rank]["memory"])
                    if trace is not None:
                        check(
                            {k: len(v) for k, v in trace.times.items()}
                            == dict(
                                inputs=2, targets=2, forward=2, backward=2, clip=1, optimizer=1
                            ),
                            "incomplete trace",
                        )
                    return capture.finish(opt, metrics, seconds=seconds, memory=reading), elapsed

                parts = self._boundary("end", observe, same=False)
                event, memory = _assemble(
                    self.plan, self.mode, i, parts, self.schedule[offset - 1][1]
                )
                self.order.append(event)
                return {**metrics, **memory}
            finally:
                if capture is not None:
                    capture.rows.clear()
                    capture.net = None

    def complete(self):
        """Return the private body for rank zero to seal after teardown with clock.finish()."""
        with self._action():

            def checked_teacher():
                check(
                    _teacher(self.extra.teacher, self.device) == self._versions, "changed teacher"
                )
                return obs.teacher_hash(self.extra.teacher)

            return self.order.finish(self._boundary("complete", checked_teacher))

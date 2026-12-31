"""Separate, opt-in timing and conversion passes. Never used for clean clocks."""

from contextlib import nullcontext
import time

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from reader_cost import stamp
from restart_audit import check
from .cache import storage, view

PHASES = ("denoiser", "vocabulary", "other")


class _Model:
    def __init__(self, net, probe):
        self._net = net
        self._probe = probe

    def __getattr__(self, name):
        return getattr(self._net, name)

    def denoise(self, *args, **kwargs):
        return self._probe.run("denoiser", self._net.denoise, *args, **kwargs)

    def logits(self, *args, **kwargs):
        return self._probe.run("vocabulary", self._net.logits, *args, **kwargs)


class Probe(TorchDispatchMode):
    def __init__(self, net, mode):
        super().__init__()
        check(mode in ("phase", "cast"), "unknown diagnostic")
        self.mode = mode
        self.net = net
        self.ptrs = {storage(p) for p in net.parameters() if p.dtype == torch.float32}
        self.table = view(net.table.weight[: net.cfg.text_vocab])
        self.phase = "other"
        self.rows = []

    def wrap(self, net):
        check(net is self.net, "wrong probe")
        return _Model(net, self)

    def observe(self):
        return self if self.mode == "cast" else nullcontext()

    def run(self, phase, call, *args, **kwargs):
        check(self.phase == "other" and phase not in self.seen, "duplicate phase")
        self.seen.add(phase)
        self.phase = phase
        if self.mode == "phase":
            start = stamp()
        try:
            return call(*args, **kwargs)
        finally:
            if self.mode == "phase":
                self.row[phase] = [v - u for u, v in zip(start, stamp())]
            self.phase = "other"

    def step(self, iterator):
        self.seen = set()
        self.row = {k: dict(copies=0, bytes=0, cpu_ns=0, tied=0) for k in PHASES}
        start = stamp()
        result = next(iterator)
        if self.mode == "phase":
            end = stamp()
            self.row["other"] = [
                end[i] - start[i] - self.row["denoiser"][i] - self.row["vocabulary"][i]
                for i in (0, 1)
            ]
            check(min(min(v) for v in self.row.values()) > 0, "invalid phase clock")
        check(self.seen == {"denoiser", "vocabulary"}, "missing phase")
        self.rows.append(self.row)
        return result

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            (
                (
                    func is torch.ops.aten._to_copy.default
                    and kwargs.get("dtype") == torch.bfloat16
                )
                or (func is torch.ops.aten.to.dtype and args[1] == torch.bfloat16)
            )
            and args[0].dtype == torch.float32
            and storage(args[0]) in self.ptrs
        ):
            row = self.row[self.phase]
            start = time.process_time_ns()
            out = func(*args, **kwargs)
            row["cpu_ns"] += time.process_time_ns() - start
            check(
                out.dtype == torch.bfloat16 and storage(out) != storage(args[0]),
                "expected materialized BF16 output",
            )
            row["copies"] += 1
            row["bytes"] += out.numel() * out.element_size()
            row["tied"] += int(view(args[0]) == self.table)
            return out
        return func(*args, **kwargs)

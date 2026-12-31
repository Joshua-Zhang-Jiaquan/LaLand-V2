"""Private F2 inference views. The writer, lexical routing and all parameters remain fixed."""

from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace

import torch
import architecture
from cycle_three.model import Model as Aligned
from cycle_four.model import ResidualConfig
from cycle_four.reader import ResidualReader
from cued_gate import reader as cue
from confirmation_training.binding import bind
from donor_65.members import require
from . import state, check

active = ContextVar("capped_memory_call", default=None)


@contextmanager
def setting(rule, audit=False):
    require(
        active.get() is None
        and rule in state.MODES
        and type(audit) is bool
        and not torch.is_grad_enabled(),
        "inference context only",
    )
    report = dict(calls=0)
    token = active.set((rule, audit, report))
    try:
        yield report
        require(report["calls"] == 1, "expected a single partition")
    finally:
        active.reset(token)


def read(scan, pos, chosen, keys, values, mode, disable_sparse=False):
    item = active.get()
    require(item is not None and not torch.is_grad_enabled(), "missing private scope")
    rule, audit, report = item
    report["calls"] += 1
    require(report["calls"] == 1, "unexpected repeated call")
    bank = state.partition(
        scan, pos, chosen, keys, values, mode, disable_sparse, rule=rule
    )
    if audit:
        oracle = check.enumerate_states(keys, values, pos, chosen)
        report["reference"] = check.compare(oracle, rule, bank)
    return bank


class Global(architecture.Model):
    prepare = bind(architecture.Model.prepare, memory=SimpleNamespace(partition=read))


class Cued(architecture.Model):
    prepare = bind(cue._Network.prepare, memory=SimpleNamespace(partition=read))


class DirectView(Aligned, Global):
    def __init__(self, c):
        super().__init__(c)
        self.refiner = ResidualReader(self.refiner)


class CueView(Aligned, Cued):
    def __init__(self, c):
        super().__init__(c)
        self.refiner = ResidualReader(self.refiner)


def view(net):
    require(
        not net.training
        and type(net) in (Aligned, cue.Reader)
        and type(net.cfg) in (ResidualConfig, cue.CorrectionConfig)
        and net.cfg.hierarchy is False
        and net.cfg.memory == "additive"
        and net.cfg.correction == "surviving"
        and net.cfg.location == "local"
        and net.cfg.rounds == 2
        and isinstance(net.refiner, ResidualReader),
        "expected evaluation-mode F2",
    )
    cls = DirectView if type(net) is Aligned else CueView
    with torch.device("meta"):
        trial = cls(net.cfg)
    trial.load_state_dict(net.state_dict(), strict=True, assign=True)
    require(
        all(
            a.data_ptr() == b.data_ptr() and a.device == b.device and a.dtype == b.dtype
            for a, b in zip(
                net.state_dict().values(), trial.state_dict().values(), strict=True
            )
        ),
        "reader weights changed",
    )
    return trial.requires_grad_(False).eval()

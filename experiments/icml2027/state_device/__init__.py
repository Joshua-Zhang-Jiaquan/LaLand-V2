"""Explicit, single-stream qualification candidate. No launcher or trainer registration."""

from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from itertools import chain
from types import MethodType

import torch

import state_joint
import state_scale as scale
import state_speed
from stream_cast.candidate import require
from .vocabulary import ce, current

__all__ = ["Candidate", "row_scope"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Candidate:
    """Bind a single arm, width and explicit device before constructing weights."""

    arm: str
    size: str
    width: int
    device: torch.device
    mode: str

    def __post_init__(self):
        d = self.device
        require(
            type(self.mode) is str
            and type(d) is torch.device
            and (
                (self.mode == "cpu_mirror" and self.size == "tiny" and d == torch.device("cpu"))
                or (
                    self.mode == "cuda_bf16"
                    and self.size == "200m"
                    and d.type == "cuda"
                    and d.index is not None
                    and d.index >= 0
                )
            ),
            "expected tiny CPU mirror or 200m qualification on an indexed CUDA device",
        )
        scale.describe(self.arm, self.width, size=self.size, segment=self.segment, group=self.group)

    @property
    def segment(self):
        return 64 if self.size == "tiny" else 4096

    @property
    def group(self):
        return 2 if self.size == "tiny" else 16

    def _ready(self):
        require(
            torch.get_default_device() == torch.device("cpu")
            and torch.get_default_dtype() == torch.float32,
            "expected CPU FP32 initialization",
        )
        current(self.device)
        if self.device.type == "cuda":
            require(
                "H100" in torch.cuda.get_device_name(self.device)
                and torch.cuda.get_device_capability(self.device) == (9, 0)
                and torch.cuda.is_bf16_supported(including_emulation=False),
                "native BF16 H100 required",
            )

    def make(self):
        self._ready()
        net = scale.make(self.arm, self.size).to(device=self.device, non_blocking=False)
        net._candidate = self
        net._in_row = False
        net.forward = MethodType(_forward, net)
        net._ce = MethodType(ce, net)
        _student(net)
        return net

    def inputs(self, bundle, begin, indices, step, device, recipe):
        require(
            device == self.device and getattr(recipe, "arm", None) == self.arm,
            "wrong row device or arm",
        )
        require(scale._recipe(recipe, step, self.width) == (self.size, self.segment), "wrong stage")
        self._ready()
        # Native AR corruption is deterministic. Plan on the host once so a
        # pageable NumPy index never backs an unfinished asynchronous copy.
        host, linked, seeds = scale.inputs(
            bundle, begin, indices, step, torch.device("cpu"), recipe
        )
        require(host[0].shape == (1, self.width), "wrong source width")

        def copy(x):
            return x.to(device=self.device, non_blocking=False, copy=True)

        ids, mask, t = map(copy, host[:3])
        old = host[-1].row
        weight = copy(old.weight)
        index = copy(old.index) if old.bounds else torch.arange(self.segment, device=self.device)
        row = replace(old, weight=weight, index=index, versions=(weight._version, index._version))
        plan = state_joint._Plan(row, tuple((x, x._version) for x in (ids, mask, t)))
        return (ids, mask, t, plan), copy(linked), seeds


def _student(net):
    req = getattr(net, "_candidate", None)
    require(
        type(req) is Candidate
        and type(net) is state_joint._Student
        and net.forward.__func__ is _forward
        and net.forward.__self__ is net
        and net._ce.__func__ is ce
        and net._ce.__self__ is net,
        "expected device candidate",
    )
    req._ready()
    expected = scale._config(req.arm, req.size)
    require(
        net._study == (req.arm, "both", req.size, True, expected)
        and net._study[3] is True
        and type(net.cfg) is type(expected)
        and net.cfg == expected == net.refiner.cfg
        and all(
            type(getattr(net.cfg, f.name)) is type(getattr(expected, f.name))
            for f in fields(expected)
        )
        and net.table.weight.shape == (expected.vocab_size, expected.embed_width)
        and all(
            x.device == req.device and (not x.is_floating_point() or x.dtype == torch.float32)
            for x in chain(net.parameters(), net.buffers())
        ),
        "changed model, master precision or device",
    )
    return req


@contextmanager
def row_scope(net):
    """One forward under uncached BF16 autocast and one complete first-order backward."""
    req = _student(net)
    require(not net._in_row and net._lease is None, "nested device row")
    start = net.witness.copy()
    with state_speed.row_scope(net) as counts:
        net._in_row = True
        try:
            yield counts
            current(req.device)
        finally:
            net._in_row = False
    seen = net.witness - start
    require(
        seen["empty"] == seen["empty_replay"]
        and seen["backward"] + seen["empty"] == counts.forward == counts.replay > 0,
        "device derivative or replay counts disagree",
    )


def _forward(
    self,
    ids,
    mask,
    t,
    weight,
    segment=4096,
    group=16,
    ck=True,
    policy=None,
    evidence=None,
    teacher=None,
    seeds=None,
):
    req = self._candidate
    d = req.device
    current(d)
    require(
        self._in_row
        and self.training
        and torch.is_grad_enabled()
        and torch.is_autocast_enabled(d.type)
        and torch.get_autocast_dtype(d.type) == torch.bfloat16
        and not torch.is_autocast_cache_enabled()
        and ck is True
        and policy is evidence is None,
        "expected one uncached BF16 training row",
    )
    require(
        ids.shape == (1, req.width)
        and (segment, group) == (req.segment, req.group)
        and type(segment) is type(group) is int
        and type(weight) is state_joint._Plan
        and type(weight.row) is scale._Bound
        and weight.row.arm == req.arm
        and weight.row.segment == segment
        and type(seeds) is list
        and len(seeds) == 1
        and type(seeds[0]) is int
        and tuple(seeds) == weight.row.seeds
        and teacher is not None
        and teacher.shape == (1, req.width, self.cfg.d_model)
        and teacher.dtype in (torch.float32, torch.bfloat16)
        and not teacher.requires_grad
        and all(
            x.device == d for x in (ids, mask, t, weight.row.weight, weight.row.index, teacher)
        ),
        "mismatched plan, shape, teacher, seeds or tensor devices",
    )
    return state_joint._Student.forward(
        self, ids, mask, t, weight, segment, group, ck, policy, evidence, teacher, seeds
    )

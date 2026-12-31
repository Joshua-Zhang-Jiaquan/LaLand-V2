"""Local multi-group row experiment for the aligned cycle-four readers."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from types import CodeType

import torch

import stream_c4
from architecture import lexical, network
from confirmation_training.binding import bind
from cycle_four import model
from cycle_three import model as previous
from stream_c4 import row_scope
from stream_cast.candidate import require

from .geometry import check

_FORWARD = network.Model.forward
_CHECKPOINT = network.stream_checkpoint
(_GROUP,) = (
    code
    for code in _FORWARD.__code__.co_consts
    if type(code) is CodeType and code.co_name == "replay"
)


@dataclass
class Trace:
    """Record tiny body entries separately from checkpoint registrations."""

    groups: list = field(default_factory=list)
    group_replay: list = field(default_factory=list)
    registered: list = field(default_factory=list)
    rebuilt: list = field(default_factory=list)
    forward: list = field(default_factory=list)
    nested: list = field(default_factory=list)
    backward: list = field(default_factory=list)
    _inside: bool = False

    def wrap(self, fn, group, lease):
        # Never close over args, the prefix carry or checkpoint inputs.
        def observed(*args):
            if group:
                (self.group_replay if lease.forward_done else self.groups).append(args[0])
                self._inside = True
                try:
                    return fn(*args)
                finally:
                    # Non-reentrant early stop can interrupt a group.
                    self._inside = False
            visits = self.nested if self._inside else self.backward
            (visits if lease.forward_done else self.forward).append(args[5])
            return fn(*args)

        return observed


@contextmanager
def observe(net):
    """Optional tiny-only wrapper around one complete row including backward."""
    require(
        type(net) in _CLASSES.values()
        and net._study[2] == "tiny"
        and net._trace is None
        and net._lease is None,
        "expected an idle tiny cycle-four reader",
    )
    net._trace = Trace()
    try:
        yield net._trace
    finally:
        net._trace = None


def _prefix(past, start):
    if start == 0:
        return past is None
    return (
        type(past) is network.Carry
        and all(
            pages.start == 0 and pages.size(1) * 16 == start
            for pages in (past.keys, past.values, past.route, past.copy_ids)
        )
        and past.index.shape == (1, *lexical.INDEX_SHAPE)
        and past.index.dtype == torch.int32
    )


class _Dispatch:
    """One private global for Model.forward and its nested replay function."""

    def __init__(self, owner, width, segment, group, mode, bypass):
        self.owner = owner
        self.width = width
        self.segment = segment
        self.span = segment * group
        self.method = stream_c4.CLASSES[mode]._segment
        self.bypass = bypass
        self.trace = owner._trace
        self.next_group = self.next_segment = 0

    def __call__(self, fn, *args):
        lease = self.owner._lease
        require(lease is not None and lease.entered, "expected the original row scope")
        group = getattr(fn, "__code__", None) is _GROUP
        if group:
            require(
                fn.__globals__["stream_checkpoint"] is self
                and not lease.forward_done
                and len(args) == 3
                and args[0] == self.next_group
                and args[1] == min(self.width, args[0] + self.span)
                and _prefix(args[2], args[0]),
                "unexpected outer checkpoint",
            )
            self.next_group = args[1]
        else:
            require(
                getattr(fn, "__self__", None) is self.owner
                and getattr(fn, "__func__", None) is self.method
                and len(args) == 11
                and args[6] is True
                and args[8] is args[10] is None,
                "unexpected segment checkpoint",
            )
            start = args[5]
            require(
                0 <= start < self.width
                and start % self.segment == 0
                and args[0].shape == (1, min(self.width - start, self.segment))
                and _prefix(args[4], start),
                "unexpected segment boundary",
            )
            if not lease.forward_done:
                require(start == self.next_segment, "out-of-order segment")
                self.next_segment += args[0].size(1)
            if self.trace is not None:
                (self.trace.rebuilt if lease.forward_done else self.trace.registered).append(start)

        if self.trace is not None:
            fn = self.trace.wrap(fn, group, lease)
        if group and self.bypass:
            return fn(*args)
        return _CHECKPOINT(fn, *args)


class _Outer(previous.Model):
    _trace = None

    def forward(self, ids, mask, t, weight, segment, group, ck, policy, evidence, teacher, seeds):
        arm, mode, size, bypass, cfg = self._study
        reader = model.ResidualReader if arm in ("F2", "H2") else previous.prior.Reader
        require(
            type(self) is _CLASSES[mode]
            and self.cfg == cfg
            and type(self.copy_head) is previous.AlignedHead
            and type(self.encoder[0]) is previous.prior.LocalMixer
            and type(self.refiner) is reader
            and previous.Model.forward is _FORWARD
            and network.stream_checkpoint is _CHECKPOINT,
            "expected original aligned cycle-four reader",
        )
        require(
            self.training
            and torch.is_grad_enabled()
            and self._lease is not None
            and self._lease.entered
            and ck is True
            and teacher is policy is None
            and ids.dtype == t.dtype == torch.long
            and mask.dtype == torch.bool
            and weight.dtype == torch.float32,
            "expected one checkpointed AR row in row_scope",
        )
        width = ids.size(1)
        check(size, width, segment, group, cfg.ce_chunk)
        dispatch = _Dispatch(self, width, segment, group, mode, bypass)
        forward = bind(_FORWARD, stream_checkpoint=dispatch)
        out = forward(
            self, ids, mask, t, weight, segment, group, ck, policy, evidence, teacher, seeds
        )
        require(dispatch.next_group == dispatch.next_segment == width, "incomplete forward")
        return out


# The existing cast wrapper owns the lease and calls super().forward. Insert
# only the private forward immediately before the aligned reader base in MRO.
class _Cast(stream_c4.Cast, _Outer):
    pass


class _Both(stream_c4.Both, _Outer):
    pass


_CLASSES = dict(cast=_Cast, both=_Both)


def make(arm, mode, size="tiny", *, bypass, ce_chunk=None):
    """Construct an explicit nested control or outer bypass using the same initializer."""
    require(
        arm in model.ARMS
        and mode in _CLASSES
        and size in ("tiny", "200m")
        and type(bypass) is bool,
        "unsupported cycle-four study",
    )
    net = bind(stream_c4.make, CLASSES=_CLASSES)(arm, mode, size, ce_chunk=ce_chunk)
    net._study = (arm, mode, size, bypass, net.cfg)
    return net

"""Opt-in generated CPU study for the tied vocabulary of a tiny state_joint student."""

from contextlib import contextmanager
from contextvars import ContextVar
from types import MethodType, SimpleNamespace

import torch
from torch.nn import functional as F

from confirmation_training.binding import bind
from projection_grad.candidate import _CastAndPad, _Head
import state_direct
import state_empty
import state_joint
from state_joint import _Student
import state_speed
from stream_cast.candidate import require
from .link import Link

_active = ContextVar("ordered_table_gradient", default=None)


def _append(source, payload, witness):
    row = _active.get()
    require(row is not None and row.net.witness is witness, "missing ordered row")
    if row.net._lease.forward_done:
        # A checkpoint rebuild only supplies saved tensors. Never extend the
        # original graph a second time or carry the last forward cursor into replay.
        return _CastAndPad.apply(source, payload, witness)
    row.links += 1
    head = source if row.links == 1 else row.tail.view_as(row.tail)
    row.tail, table = Link.apply(head, payload, witness)
    return table


def _embed(table, ids):
    row = _active.get()
    require(row is not None and table is row.net.table, "unexpected embedding")
    if row.net._lease.forward_done or row.net._order == "ce_only":
        return torch.nn.Embedding.forward(table, ids)
    # Embedding gradients must enter the running FP32 sum between adjacent
    # projections. They include contributions on the padded mask-token row.
    return F.embedding(ids, row.tail)


_head = bind(_Head._ce, _CastAndPad=SimpleNamespace(apply=_append))
_aligned = bind(state_direct._ce, _Head=SimpleNamespace(_ce=_head))
_ce = bind(state_empty._ce, state_direct=SimpleNamespace(_ce=_aligned))


def make(arm, *, order="tied"):
    require(
        order in ("tied", "ce_only")
        and torch.get_default_device() == torch.device("cpu")
        and torch.get_default_dtype() == torch.float32,
        "expected generated CPU experiment",
    )
    return _install(state_joint.make(arm), order)


def _install(net, order):
    require(type(net) is _Student and net._study[2] == "tiny", "generated student only")
    require(net.cfg.ce_chunk == 256 and net._ce.__func__ is state_empty._ce, "unexpected head")
    net._order = order
    net._ce = MethodType(_ce, net)
    net.table.forward = MethodType(_embed, net.table)
    return net


@contextmanager
def row_scope(net):
    table = net.table
    require(
        _active.get() is None
        and type(net) is _Student
        and net._ce.__func__ is _ce
        and net._ce.__self__ is net
        and net._order in ("tied", "ce_only")
        and net._study[2] == "tiny"
        and net.cfg.ce_chunk == 256
        and type(table) is torch.nn.Embedding
        and table.forward.__func__ is _embed
        and table.weight.device.type == "cpu"
        and table.padding_idx is table.max_norm is None
        and not table.sparse
        and not table.scale_grad_by_freq,
        "expected one idle generated CPU student",
    )
    before = net.witness.copy()
    row = SimpleNamespace(net=net, tail=table.weight, links=0)
    with state_speed.row_scope(net) as counts:
        token = _active.set(row)
        try:
            yield counts
        finally:
            _active.reset(token)
            row.tail = None
    seen = net.witness - before
    require(
        seen["backward"] == row.links
        and seen["empty"] == seen["empty_replay"]
        and row.links + seen["empty"] == counts.forward == counts.replay > 0,
        "missing ordered backward or replay",
    )

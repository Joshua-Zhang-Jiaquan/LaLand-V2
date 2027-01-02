"""One versioned F2 replica, one private full-block reader per serial request."""

from contextlib import contextmanager
from threading import get_ident
from typing import NamedTuple

import torch

from dual_greedy.f2 import F2
from prepared_incremental import _inspect, _watch
from prepared_inference.replica import _make, _members, _precision, _stamp

from . import account


def _mode():
    _precision()
    if torch.get_num_threads() != 1:
        raise RuntimeError("one CPU thread required")


def _structure(net):
    # _watch handles module, leaf, training, hook, pointer and version changes.
    # Also detect extra parameter/buffer names or instance-level overrides.
    methods = {"forward", "prepare", "commit", "denoise", "rotation", "logits",
               "terms", "adjustment", "embed"}
    rows = []
    for m in net.modules():
        if methods.intersection(vars(m)):
            raise RuntimeError("overridden reader method")
        rows.append((type(m), tuple(m._parameters), tuple(m._buffers),
                     id(getattr(m, "cfg", None)), id(getattr(m, "c", None))))
    if net.table.max_norm is not None:
        raise RuntimeError("mutable embedding table")
    return tuple(rows)


class _Config(NamedTuple):
    max_seq: int


class _Limit(NamedTuple):
    cfg: _Config


class _Reader:
    """The only exposed model field is the sequence limit checked by joint_reader."""

    __slots__ = ("_owner", "_inner", "_limit")

    def __init__(self, owner):
        self._owner = owner
        self._inner = F2(owner._replica)
        self._limit = _Limit(_Config(owner._replica.cfg.max_seq))

    def _get(self):
        if self._inner is None or self._owner._current is not self:
            raise RuntimeError("expired F2 request")
        self._owner._active()
        return self._inner

    @property
    def net(self):
        self._get()
        return self._limit

    @property
    def position(self):
        return self._get().position

    @property
    def vocab(self):
        return self._get().vocab

    def prefill(self, prefix):
        self._get().prefill(prefix)

    def emit(self):
        return self._get().emit()

    def append(self, token):
        self._get().append(token)

    def carry(self):
        """Optional untimed audit. Return a copy of the entire committed carry."""
        from torch.utils._pytree import tree_map_only
        return tree_map_only(torch.Tensor, torch.clone, self._get().state)


class _Pool:
    def __init__(self, net):
        _mode()
        _inspect(net)
        self._thread = get_ident()
        self._current = None
        self._source = net
        self._source_stamp = _stamp(net)
        self._source_structure = _structure(net)
        # Keep version counters even though all requests run in inference mode.
        with torch.inference_mode(False), torch.no_grad(), torch.autocast("cpu", enabled=False):
            replica, self.layout = _make(net)
        _inspect(replica)
        self._replica = replica
        self._replica_structure = _structure(replica)
        self._changed = (_watch(net, source=True), _watch(replica, source=True))
        expected = account("tiny" if net.cfg.d_model == 32 else "200m", 0)
        if any(getattr(self.layout, k) != expected[k] for k in (
            "source_storage_bytes", "additional_storage_bytes",
            "prepared_bf16_values", "retained_fp32_values",
        )):
            raise ValueError("unexpected F2 weight inventory")
        for key, t in _members(replica):
            if (not t.is_cpu or t.requires_grad or torch.is_inference(t)
                    or t.dtype != (torch.bfloat16 if key[-2] else torch.float32)):
                raise RuntimeError("unexpected replica precision or ownership")
        self._check()

    def _active(self):
        if self._source is None or self._thread != get_ident():
            raise RuntimeError("expired or transferred F2 pool")
        _mode()

    def _check(self):
        self._active()
        try:
            if (any(changed() for changed in self._changed)
                    or self._source_structure != _structure(self._source)
                    or self._replica_structure != _structure(self._replica)
                    or self._source_stamp != _stamp(self._source)):
                raise RuntimeError("changed source or prepared reader")
        except BaseException:
            self._close()
            raise

    @contextmanager
    def reader(self):
        """A request is valid only after the closing verification succeeds."""
        self._check()
        if self._current is not None:
            raise RuntimeError("overlapping F2 requests")
        r = self._current = _Reader(self)
        try:
            yield r
        finally:
            r._inner = self._current = None
            self._check()

    @contextmanager
    def casts(self):
        """Wrap whole requests in an untimed dispatcher observation."""
        from prepared_inference.audit import Casts
        self._check()
        with Casts(self._replica) as observed:
            yield observed.stats
        self._check()

    def _close(self):
        if self._current is not None:
            self._current._inner = None
            self._current = None
        self._changed = self._source = self._replica = None


@contextmanager
def prepare(net):
    pool = _Pool(net)
    try:
        yield pool
        if pool._source is not None:
            pool._check()
            if pool._current is not None:
                raise RuntimeError("unclosed F2 request")
    finally:
        pool._close()

"""Opt-in CPU BF16 storage for the historical F2 and incremental 131K sessions."""

from contextlib import contextmanager
from dataclasses import replace
from threading import get_ident
from weakref import WeakSet

import torch

from dual_greedy import _id, check
from dual_greedy.f2 import F2
from prepared_inference.replica import _make, _members, _precision, _stamp
from read_incremental import Session as Incremental
from read_time_131 import Session as Native

__all__ = ["prepared"]


def _inspect(net):
    F2(net)  # The historical reader checks the model, reader, aligned head and cfg.
    c = net.cfg
    if (
        type(net.table) is not torch.nn.Embedding
        or net.table.max_norm is not None
        or net.table.weight.shape != (c.vocab_size, c.embed_width)
        or type(net.projection) is not torch.nn.Linear
        or net.projection.bias is not None
        or net.projection.weight.shape != (c.d_model, c.embed_width)
    ):
        raise ValueError("unexpected F2 table or projection")


def _watch(model, *, source=False):
    """Snapshot all module edges and versioned leaves once, including identity ties."""
    cfg = model.cfg
    modules = tuple((m, tuple(m._modules.items())) for m in model.modules())
    leaves = tuple(
        (m, field, t, t._version, t.data_ptr(), t.requires_grad)
        for m, _ in modules
        for items in (m._parameters, m._buffers)
        for field, t in items.items()
        if t is not None
    )

    def changed():
        return (
            cfg is not model.cfg
            or any(m.training or children != tuple(m._modules.items()) for m, children in modules)
            or (
                source
                and any(
                    m._forward_hooks
                    or m._forward_pre_hooks
                    or m._backward_hooks
                    or m._backward_pre_hooks
                    for m, _ in modules
                )
            )
            or any(
                m._parameters.get(field, m._buffers.get(field)) is not t
                or t._version != version
                or t.data_ptr() != ptr
                or t.requires_grad != grad
                for m, field, t, version, ptr, grad in leaves
            )
        )

    return changed


class _Tap:
    """Untimed observation of the one real prediction and its pre-acceptance index."""

    def __init__(self, session, callback):
        self._reader, self._index, self._callback = session.reader, session.index, callback

    def __getattr__(self, name):
        return getattr(self._reader, name)

    def emit(self):
        e = self._reader.emit()
        self._callback(
            self._index.position, replace(e, logits=e.logits.copy()), self._index.lookup()
        )
        return e


def _start(net, ids, key, incremental):
    return (Incremental if incremental else Native)(net, ids, key)


class _Session:
    """Expose decisions and scalar diagnostics only. Never return the internal model."""

    def __init__(self, owner, ids, key, incremental, observer):
        self._owner = owner
        self._queries = dict(reader=0, query=0)
        self._body = {}
        self._observe = observer is not None
        with owner._use(self) as net:
            s = _start(net, ids, key, incremental)
            self._inner = s
            self._layers = len(net.body)
            self._prefix = s.reader.base.position
            self._lexical = s.index.position
            if self._observe:
                s.reader = _Tap(s, observer)
            owner._check()
        owner._sessions.add(self)

    @property
    def queries(self):
        return self._queries.copy()

    @property
    def body_work(self):
        return self._body.copy()

    @property
    def _request(self):
        self._owner._active()
        return self._inner

    @property
    def count(self):
        return self._request.count

    @property
    def odds(self):
        return self._request.odds

    @property
    def neural_position(self):
        return self._request.reader.base.position

    @property
    def lexical_position(self):
        return self._request.index.position

    @property
    def pending(self):
        return self._request.reader.base.read is not None

    @property
    def meter(self):
        s = self._request
        if isinstance(s, Incremental):
            return s.meter.copy()
        n = s.count
        end = self._prefix % 32 + n
        return dict(
            neural_prefix=self._prefix,
            lexical_prefix=self._lexical,
            queries_per_block=s.n,
            layers=self._layers,
            blocks=(end + 31) // 32 if n else 0,
            commits=end // 32,
            accepted=n,
            body_positions_per_layer=32 * n,
            pointer_positions=32 * n,
            vocab_positions=n,
            block_kv_bytes=0,
            block_kv_peak_bytes=0,
        )

    def carry(self):
        """Optional independent state for checks. This copies the full archive."""
        from torch.utils._pytree import tree_map_only

        with self._owner._use(self):
            return tree_map_only(torch.Tensor, torch.clone, self._request.reader.base.state)

    def _step(self, token):
        with self._owner._use(self):
            row = self._request._step(token)
            if self._observe:
                self._owner._check()
            return row

    def teacher_forced(self, ids):
        for token in ids:
            yield self._step(_id(token, self._request.reader.vocab))

    def generate(self, count):
        check(type(count) is int and count >= 0, "expected a nonnegative ID count")
        for _ in range(count):
            yield self._step(None)


class _Prepared:
    def __init__(self, model):
        _precision()
        _inspect(model)
        self._thread = get_ident()
        self._source = model
        self._initial = _stamp(model)
        # Keep version counters on the replica too, even in inference_mode.
        with torch.inference_mode(False), torch.no_grad(), torch.autocast("cpu", enabled=False):
            replica, self.layout = _make(model)
        self._replica = replica
        _inspect(replica)
        for key, t in _members(replica):
            if t.dtype != (torch.bfloat16 if key[-2] else torch.float32) or t.requires_grad:
                raise RuntimeError("wrong prepared precision")
        self._changed = (_watch(model, source=True), _watch(replica))
        self._current = None
        self._sessions = WeakSet()
        self._hooks = []
        self._body_hooks = []
        self._check(full=True)
        for name, layer in (("reader", replica.refiner), ("query", replica.refiner.query)):

            def hit(module, inputs, output, name=name):
                self._current._queries[name] += 1

            self._hooks.append(layer.register_forward_hook(hit))

    def _active(self):
        if self._source is None or get_ident() != self._thread:
            raise RuntimeError("expired or transferred request")

    def _check(self, full=False):
        self._active()
        _precision()
        try:
            if any(fn() for fn in self._changed) or (
                full and _stamp(self._source) != self._initial
            ):
                raise RuntimeError("changed source or prepared weights")
        except RuntimeError:
            self._close()
            raise

    @contextmanager
    def _use(self, session):
        self._check()
        if self._current is not None:
            raise RuntimeError("nested request")
        if session._observe and not self._body_hooks:
            for i, layer in enumerate(self._replica.body):

                def count(module, inputs, output, i=i):
                    work = self._current._body
                    work[i] = work.get(i, 0) + inputs[0].size(-2)

                self._body_hooks.append(layer.qkv.register_forward_hook(count))
        if not session._observe:
            while self._body_hooks:
                self._body_hooks.pop().remove()
        self._current = session
        try:
            yield self._replica
        finally:
            self._current = None

    def _close(self):
        for h in self._hooks + self._body_hooks:
            h.remove()
        for s in self._sessions:
            s._inner = None
        self._changed = self._replica = self._source = None

    def session(self, ids, key, *, incremental, observer=None):
        if type(incremental) is not bool or (observer is not None and not callable(observer)):
            raise ValueError("expected boolean incremental and optional callable observer")
        self._check(full=True)
        return _Session(self, ids, key, incremental, observer)

    @contextmanager
    def casts(self):
        from prepared_inference.audit import Casts

        self._check(full=True)
        with Casts(self._replica) as probe:
            yield probe.stats
        self._check(full=True)


@contextmanager
def prepared(model):
    """Prepare once for one or more independent supervised or greedy requests."""
    reader = _Prepared(model)
    try:
        yield reader
        if reader._source is not None:
            reader._check(full=True)
    finally:
        reader._close()

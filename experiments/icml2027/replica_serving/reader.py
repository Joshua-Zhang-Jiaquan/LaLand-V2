"""Single-owner, forward-only placement diagnostic. CUDA BF16 is unqualified."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from threading import get_ident
from types import SimpleNamespace
from typing import NamedTuple

import torch

import model as block
from confirmation_training.binding import bind
from controls import attention, network, sparse
from resident_cache import reader as resident
from resident_cache.storage import require

from . import storage


def _layers(base, capacity, counts):
    """Bind at the same native extension points as resident_cache.reader._layers.

    Its storage calls are inside closures. Bind the two native functions directly
    to keep the CPU-only reader and all process globals unchanged.
    """
    if base.cfg.family == "dense":

        def dense(q, k, v, past, config):
            keys = storage.append(None if past is None else past.keys, k, 2, capacity, counts)
            values = storage.append(None if past is None else past.values, v, 2, capacity, counts)
            out = attention.sdpa(q, keys._prefix(), values._prefix())
            return out, attention.LayerCache(keys, values)

        call = bind(network.Layer.forward, attention=SimpleNamespace(exact=dense))
    else:

        def pages(past, aligned, completed):
            if not completed:
                return past
            x = block.pages(aligned[:, :completed])
            return storage.append(past, x, 1, capacity // 16, counts)

        read = bind(sparse.sparse, _append=pages)
        call = bind(network.Layer.forward, sparse=SimpleNamespace(sparse=read))
    return tuple(call.__get__(layer, network.Layer) for layer in base.layers)


@dataclass(slots=True)
class _Lease:
    owner: object
    precision: torch.dtype
    stream: object
    current: int = 0


class _State(NamedTuple):
    length: int
    layers: tuple
    last: torch.Tensor
    index: object
    mass: torch.Tensor
    lease: _Lease


def _identity(model, device):
    require(
        not any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules()),
        "expected an unhooked evaluation model",
    )
    stamp = []
    for t in (*model.parameters(), *model.buffers()):
        require(
            not torch.is_inference(t) and t.device == device and t.dtype == torch.float32,
            "expected FP32 weights on one device created outside inference mode",
        )
        stamp.append((id(t), t._version, t.data_ptr()))
    return tuple(stamp)


def _execution(device):
    if torch.is_autocast_enabled(device.type):
        precision = torch.get_autocast_dtype(device.type)
        require(precision == torch.bfloat16, "expected BF16 autocast")
    else:
        require(device.type == "cpu", "CUDA inference requires BF16 autocast")
        precision = torch.float32
    stream = torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None
    return precision, stream


class Reader:
    """Reuse the reader across fresh requests. Each returned state permits one continuation.

    Use one thread, an unmodified eval control and one precision and stream per request.
    Treat returned states as opaque. A prefix commit inside predict consumes its input
    even when no successor is requested. Discard the request after an execution failure.
    Counts are cumulative K/V allocations and writes, excluding sparse partial blocks.
    """

    __getattr__ = resident.Reader.__getattr__

    def __init__(self, base, capacity):
        require(
            type(base) is network.Control
            and base.cfg.family in ("dense", "sparse", "hybrid")
            and len(base.layers) == base.cfg.layers
            and all(type(layer) is network.Layer and layer.cfg is base.cfg for layer in base.layers)
            and base.bos.device.type in ("cpu", "cuda")
            and type(capacity) is int
            and 0 < capacity <= base.cfg.max_seq
            and capacity % 32 == 0,
            "expected a full-cache control and a block-aligned capacity",
        )
        self._base = base
        self._capacity = capacity
        self._device = base.bos.device
        self._thread = get_ident()
        self._owner = object()
        self._stamp = _identity(base, self._device)
        self._depth = 0
        self.cfg = base.cfg
        self.counts = Counter()
        self.layers = _layers(base, capacity, self.counts)

    @property
    def capacity(self):
        return self._capacity

    def eval(self):
        """Support controls.meter without changing the underlying model mode."""
        require(_identity(self._base, self._device) == self._stamp, "control changed")
        return self

    def _history(self, state, precision):
        # Preflight every layer before the first layer can advance any frontier.
        c = self.cfg
        b = state.last.size(0)
        h, d = c.kv_heads, c.dh
        dense = c.family == "dense"
        axis = 2 if dense else 1
        length = state.length if dense else 2 * (state.length // 32)
        shape = (b, h, self.capacity, d) if dense else (b, self.capacity // 16, h, 16, d)
        require(
            len(state.layers) == c.layers and state.last.shape == (b, 1, c.d_model),
            "incompatible state geometry",
        )
        for layer in state.layers:
            for span in (layer.keys, layer.values):
                storage.validate(span, axis, length, shape, precision, self._device)
            if not dense:
                for part in (layer.partial_k, layer.partial_v):
                    require(
                        part.shape == (b, h, state.length % 32, d)
                        and part.device == self._device
                        and part.dtype == precision,
                        "incompatible partial block",
                    )

    def _guard(self, state, diagnostics):
        require(get_ident() == self._thread, "reader has a single owner thread")
        require(
            diagnostics is None
            or (
                type(diagnostics) is dict
                and not diagnostics.keys() & {"force", "shuffle", "no_sparse", "no_linear"}
            ),
            "serving accepts no routing intervention",
        )
        if not self._depth:
            require(
                self.cfg is self._base.cfg and _identity(self._base, self._device) == self._stamp,
                "control changed",
            )
        precision, stream = _execution(self._device)
        if state is not None:
            require(type(state) is _State and state.lease.owner is self._owner, "foreign state")
            require(state.lease.current == id(state), "stale or forked state")
            require(
                state.lease.precision == precision and state.lease.stream == stream,
                "changed inference precision or stream",
            )
            if not self._depth:
                self._history(state, precision)
        return precision, stream

    def _shape(self, ids, state, *, empty=False):
        require(
            torch.is_tensor(ids)
            and ids.ndim == 2
            and ids.dtype == torch.long
            and ids.device == self._device
            and ids.size(0) > 0
            and (empty or ids.size(1) > 0)
            and (state is None or len(ids) == len(state.last)),
            "expected matching clean token rows",
        )
        require(
            ids.size(1) + (0 if state is None else state.length) <= self.capacity,
            "request exceeds capacity",
        )

    @contextmanager
    def _native(self):
        # Native commit validates all IDs before the first 4096-token cut.
        # Greedy and sampled decode produce valid IDs without a host sync per token.
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1

    def hidden_causal(self, ids, state=None, *, diagnostics=None, ck=False, keep=0):
        precision, stream = self._guard(state, diagnostics)
        self._shape(ids, state)
        require(
            not torch.is_grad_enabled() and not ck and not keep,
            "use inference without checkpointing",
        )
        if not self._depth:
            require(bool(((ids >= 0) & (ids < self.cfg.text_vocab)).all()), "invalid clean IDs")
        if state is not None:
            # Consume even before the first sparse page is complete. Do not keep a
            # reference from the reader back to a finished or discarded request.
            state.lease.current = 0
        hidden, cache = network.Control.hidden_causal(self, ids, state, diagnostics=diagnostics)
        lease = _Lease(self._owner, precision, stream)
        result = _State(*cache, lease)
        lease.current = id(result)
        self.counts["requests"] += int(state is None)
        self.counts["segments"] += 1
        self.counts["committed_tokens"] += ids.numel()
        return hidden, result

    def commit(self, ids, state=None, seeds=42, diagnostics=None):
        self._guard(state, diagnostics)
        self._shape(ids, state)
        with self._native():
            return network.Control.commit(self, ids, state, seeds=seeds, diagnostics=diagnostics)

    def predict(
        self,
        state,
        greedy=True,
        seed=42,
        generate=True,
        diagnostics=None,
        prefix=None,
        return_state=False,
    ):
        self._guard(state, diagnostics)
        require(
            all(type(x) is bool for x in (greedy, generate, return_state))
            and (generate or not return_state),
            "invalid prediction mode",
        )
        width = 0
        if prefix is not None:
            require(torch.is_tensor(prefix), "expected prefix tokens")
            if prefix.ndim == 1:
                prefix = prefix[None]
            self._shape(prefix, state, empty=True)
            width = prefix.size(1)
            require(width < 32, "expected 0..31 prefix tokens")
        n = 0 if state is None else state.length
        require(n + (32 if generate else width + 1) <= self.capacity, "prediction exceeds capacity")
        if generate and not greedy:
            b = len(state.last) if state is not None else 1 if prefix is None else len(prefix)
            network.row_seeds(seed, b, self._device)
        with self._native():
            return network.Control.predict(
                self,
                state,
                greedy=greedy,
                seed=seed,
                generate=generate,
                diagnostics=diagnostics,
                prefix=prefix,
                return_state=return_state,
            )

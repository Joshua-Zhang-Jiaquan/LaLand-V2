"""Reuse the native control, attention and decode code with bounded CPU cache writes."""

from collections import Counter
from types import SimpleNamespace
from typing import NamedTuple

import torch
from torch.utils._pytree import tree_map

import model as block
from architecture.archive import Pages
from confirmation_training.binding import bind
from controls import attention, network, sparse

from .storage import Span, append, require


class _State(NamedTuple):
    length: int
    layers: tuple
    last: torch.Tensor
    index: object
    mass: torch.Tensor
    owner: object
    precision: object


def _precision():
    if not torch.is_autocast_enabled("cpu"):
        return None
    dtype = torch.get_autocast_dtype("cpu")
    require(dtype == torch.bfloat16, "expected BF16 autocast")
    return dtype


def _layers(base, capacity, counts):
    def dense(q, k, v, past, config):
        require(config.family == "dense", "wrong attention")
        a = append(None if past is None else past.keys, k, 2, capacity, counts)
        b = append(None if past is None else past.values, v, 2, capacity, counts)
        return attention.sdpa(q, a._prefix(), b._prefix()), attention.LayerCache(a, b)

    def pages(past, aligned, completed):
        if not completed:
            return past
        x = block.pages(aligned[:, :completed])
        return append(past, x, 1, capacity // 16, counts)

    sparse_read = bind(sparse.sparse, _append=pages)
    forward = bind(
        network.Layer.forward,
        attention=SimpleNamespace(exact=dense),
        sparse=SimpleNamespace(sparse=sparse_read),
    )
    return tuple(forward.__get__(layer, network.Layer) for layer in base.layers)


def _identity(base):
    # A fresh control may change precision during autocast, but must not be edited.
    require(
        not any(m.training or m._forward_hooks or m._forward_pre_hooks for m in base.modules()),
        "expected an unhooked evaluation model",
    )
    result = []
    for x in (*base.parameters(), *base.buffers()):
        require(
            x.device.type == "cpu" and not torch.is_inference(x),
            "use CPU weights created outside inference mode",
        )
        result.append((id(x), x._version, x.data_ptr(), x.dtype))
    return tuple(result)


class Reader:
    """Single-threaded, request-local adapter on an unmodified, standard evaluation control.

    Never edit the source, cache or returned states. The only public state conversion is export.
    Constructing another reader creates an independent history domain. No training entry point.
    """

    def __init__(self, m, *, capacity):
        require(
            type(m) is network.Control
            and m.cfg.family in ("dense", "sparse", "hybrid")
            and all(type(layer) is network.Layer for layer in m.layers)
            and type(capacity) is int
            and 0 < capacity <= min(16384, m.cfg.max_seq)
            and capacity % 32 == 0,
            "expected a standard full-cache control and a short, block-aligned capacity",
        )
        self._base = m
        self.capacity = capacity
        self._token = object()
        self._stamp = _identity(m)
        self.cfg = m.cfg
        self.counts = Counter()
        self.layers = _layers(m, capacity, self.counts)

    def __getattr__(self, name):
        if name in (
            "training",
            "bos",
            "projection",
            "table",
            "hash_planes",
            "rotation",
            "final",
            "_start",
            "logits",
        ):
            return getattr(self._base, name)
        raise AttributeError(name)

    def _guard(self, state, *, export=False):
        require(
            self.cfg is self._base.cfg and _identity(self._base) == self._stamp, "control changed"
        )
        require(
            state is None or (type(state) is _State and state.owner is self._token), "foreign state"
        )

        if not export:
            current = _precision()
            require(state is None or state.precision == current, "changed inference precision")

    def hidden_causal(self, ids, state=None, *, diagnostics=None, ck=False, keep=0):
        # Called by the original Control.commit and Control.predict. Dense and
        # partially filled sparse states share the same clean-token length.
        self._guard(state)
        pos = 0 if state is None else state.length
        require(
            not torch.is_grad_enabled()
            and not ck
            and not keep
            and ids.device.type == "cpu"
            and ids.ndim == 2
            and ids.size(0) > 0
            and ids.dtype == torch.long
            and bool(((ids >= 0) & (ids < self.cfg.text_vocab)).all())
            and pos + ids.size(1) <= self.capacity,
            "need a no-grad append within capacity",
        )
        hidden, cache = network.Control.hidden_causal(self, ids, state, diagnostics=diagnostics)
        return hidden, _State(*cache, self._token, _precision())

    def commit(self, ids, state=None, seeds=42, diagnostics=None):
        self._guard(state)
        require(
            ids.device.type == "cpu"
            and ids.ndim == 2
            and ids.size(0) > 0
            and ids.size(1) + (0 if state is None else state.length) <= self.capacity,
            "prompt exceeds capacity or has invalid shape",
        )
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
        self._guard(state)
        require(prefix is None or prefix.device.type == "cpu", "CPU prefix required")
        width = 0 if prefix is None else prefix.size(-1)
        need = 32 if generate else width + 1
        require(
            (0 if state is None else state.length) + need <= self.capacity,
            "prediction exceeds capacity",
        )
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

    @torch.no_grad()
    def export(self, state):
        """Independent visible copy for checks only. Never include it in the measured path."""
        self._guard(state, export=True)
        if state is None:
            return None

        def clone(x):
            if isinstance(x, Span):
                value = x._prefix().clone(memory_format=torch.contiguous_format)
                return value if self.cfg.family == "dense" else Pages((value,))
            return x.clone() if isinstance(x, torch.Tensor) else x

        return tree_map(clone, network.State(*state[:-2]))

"""Request-local inference replica of the frozen research reader. No trainer calls."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from threading import get_ident

import torch
from torch import nn

from architecture import Model


@dataclass(frozen=True, slots=True)
class Layout:
    source_storage_bytes: int
    additional_storage_bytes: int
    prepared_bf16_values: int
    retained_fp32_values: int
    parameter_objects: int
    buffer_objects: int


def _precision():
    if (
        not torch.is_inference_mode_enabled()
        or torch.is_grad_enabled()
        or not torch.is_autocast_enabled("cpu")
        or torch.get_autocast_dtype("cpu") != torch.bfloat16
        or torch.is_autocast_cache_enabled()
    ):
        raise RuntimeError("requires CPU BF16 autocast with cache disabled inside inference_mode")


def _members(model):
    """Collect the exact tensor uses, including aliases of the same Parameter."""
    for name, layer in model.named_modules(remove_duplicate=False):
        if layer.training:
            raise RuntimeError("frozen eval-mode model required")
        if any(
            (
                layer._forward_hooks,
                layer._forward_pre_hooks,
                layer._backward_hooks,
                layer._backward_pre_hooks,
            )
        ):
            raise RuntimeError("hooks are outside the immutable reader")
        for field, p in layer._parameters.items():
            if p is not None:
                # The table feeds only a BF16-autocast linear embedding projection
                # and the transposed output path. The time embedding remains FP32.
                eligible = type(layer) is nn.Linear or layer is model.table
                yield (name, field, id(layer), eligible, False), p
        for field, b in layer._buffers.items():
            if b is not None:
                yield (name, field, id(layer), False, True), b


def _stamp(model):
    records = []
    for key, v in _members(model):
        if torch.is_inference(v) or not v.is_cpu or v.dtype != torch.float32:
            raise RuntimeError("requires ordinary versioned CPU FP32 parameters and buffers")
        records.append((key, id(v), v.data_ptr(), v._version, v.shape, v.stride(), v.requires_grad))
    return (id(model.cfg), tuple(records))


def _storage(t):
    return t.untyped_storage().data_ptr(), t.untyped_storage().nbytes()


def _make(model):
    memo = {}
    seen = {}
    casts = kept = params = buffers = 0
    for key, p in _members(model):
        eligible, buffer = key[-2:]
        if id(p) in memo:
            if memo[id(p)].dtype != (torch.bfloat16 if eligible else torch.float32):
                raise ValueError("a tied parameter crosses incompatible precision roles")
            continue
        ptr, n = _storage(p)
        if ptr in seen or not p.is_contiguous() or p.storage_offset() or p.numel() * 4 != n:
            raise ValueError(
                "only complete, contiguous parameters with identity ties are supported"
            )
        seen[ptr] = n
        dtype = torch.bfloat16 if eligible else torch.float32
        value = p.detach().to(dtype=dtype, copy=True)
        memo[id(p)] = value if buffer else nn.Parameter(value, requires_grad=False)
        casts += p.numel() * eligible
        kept += p.numel() * (not eligible)
        params += int(not buffer)
        buffers += int(buffer)
    # Supplying the memo before deepcopy avoids a temporary second FP32 model.
    # No source parameter, leaf gradient, hook or storage is written.
    replica = deepcopy(model, memo)
    owned = dict(_storage(p) for _, p in _members(replica))
    if set(owned) & set(seen) or sum(owned.values()) != 2 * casts + 4 * kept:
        raise RuntimeError("unexpected alias or replica payload")
    return replica, Layout(sum(seen.values()), sum(owned.values()), casts, kept, params, buffers)


class _Reader:
    """Minimal capability surface. Delegates all numeric work and RNG to Model."""

    __slots__ = ("_source", "_replica", "_thread", "_signature", "layout")

    def __init__(self, model):
        _precision()
        if type(model) is not Model:
            raise TypeError("only the native frozen research reader is supported")
        self._thread = get_ident()
        self._source = model
        self._signature = _stamp(model)
        self._replica, self.layout = _make(model)
        self._check()

    def _active(self):
        if self._source is None or get_ident() != self._thread:
            raise RuntimeError("expired or transferred reader")

    def _check(self):
        self._active()
        _precision()
        try:
            if _stamp(self._source) != self._signature:
                raise RuntimeError("changed source, prepare a new request")
        except RuntimeError:
            self._close()
            raise

    def _close(self):
        self._replica = self._source = self._signature = None

    @property
    def cfg(self):
        self._active()
        return self._replica.cfg

    @property
    def training(self):
        return False

    @property
    def bos(self):
        self._active()
        # Public evaluation adapters use device and dtype. No storage escapes here.
        return self._replica.bos.detach().clone()

    def commit(self, *args, **kwargs):
        self._check()
        return self._replica.commit(*args, **kwargs)

    def predict(self, *args, **kwargs):
        self._check()
        return self._replica.predict(*args, **kwargs)

    def logits(self, h):
        self._check()
        return self._replica.logits(h)

    def score_slots(self, h, bank, selection, *, copy=True):
        self._check()
        return self._replica.score_slots(h, bank, selection, copy=copy)

    def rotation(self, x, offset=0):
        self._check()
        return self._replica.rotation(x, offset)

    def prepare(
        self,
        blocks,
        rot,
        ck=False,
        training_labels=False,
        past=None,
        commit_only=False,
        diagnostics=None,
        *,
        seeds=None,
        prepared_latent=None,
        read_only=False,
    ):
        self._check()
        if ck or training_labels:
            raise ValueError("training and checkpoint replay unavailable")
        return self._replica.prepare(
            blocks,
            rot,
            False,
            False,
            past,
            commit_only,
            diagnostics,
            seeds=seeds,
            prepared_latent=prepared_latent,
            read_only=read_only,
        )

    def denoise(self, noisy, t, rot, plan, bank):
        self._check()
        return self._replica.denoise(noisy, t, rot, plan, bank)


@contextmanager
def prepared(model):
    """Independent immutable CPU shadow. The context owns every prepared parameter."""
    session = _Reader(model)
    try:
        yield session
    finally:
        session._close()

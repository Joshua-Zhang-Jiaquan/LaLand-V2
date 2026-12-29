"""Isolated references for two forms of request-local reuse in frozen inference."""

import torch
from torch.nn import functional as F

from architecture.network import Model
from evaluation import inference


class ProjectionCache:
    """Cache only the two output matrices, leaving embeddings and linear operators untouched.

    Construct and use in a single serial, immutable CPU BF16 inference request. Parameters
    must be ordinary tensors with version counters. Aliased .data writes are unsupported.
    """

    predict = Model.predict
    score_slots = Model.score_slots

    def __init__(self, model):
        if type(model) is not Model:
            raise TypeError("requires the frozen research Model")
        self.model = model
        self._weights = (model.table.weight, model.projection.weight)
        if any(torch.is_inference(p) for p in self._weights):
            raise ValueError("construct the model outside inference mode")
        self._versions = tuple(p._version for p in self._weights)
        self._check()
        table, proj = self._weights
        self.table_bf16 = table[: model.cfg.text_vocab].to(torch.bfloat16)
        self.project_bf16 = proj.T.to(torch.bfloat16)

    def __getattr__(self, name):
        return getattr(self.model, name)

    def _check(self):
        if (
            self.model.training
            or not torch.is_inference_mode_enabled()
            or not torch.is_autocast_enabled("cpu")
            or torch.get_autocast_dtype("cpu") != torch.bfloat16
            or torch.is_autocast_cache_enabled()
        ):
            raise RuntimeError("requires immutable eval and CPU BF16 inference with cache disabled")
        for p, ref, version in zip(
            (self.model.table.weight, self.model.projection.weight),
            self._weights,
            self._versions,
            strict=True,
        ):
            if (
                p is not ref
                or p._version != version
                or p.dtype != torch.float32
                or p.device.type != "cpu"
            ):
                raise RuntimeError("changed or incompatible FP32 source")

    def logits(self, h):
        self._check()
        reduced = F.linear(h, self.project_bf16)
        return F.linear(reduced, self.table_bf16).float()


@torch.no_grad()
def shared_continuation_nll(m, ctx, target):
    """One read-only plan per visited block. Keep canonical commit behavior at every boundary."""
    if type(m) not in (Model, ProjectionCache):
        raise TypeError("requires a research model or its projection cache")
    inference._check_ids(m, target)
    b, n = target.shape
    state, prefix = ctx.state, ctx.prefix
    offset = ctx.length - prefix.size(1)
    if (
        len(prefix) != b
        or ctx.length + n > m.cfg.max_seq
        or prefix.size(1) >= 32
        or offset != (0 if state is None else 16 * state.keys.size(1))
    ):
        raise ValueError("misaligned context or invalid continuation length")
    if prefix.size(1):
        inference._check_ids(m, prefix)
    losses = []
    j = 0
    while j < n:
        y = target.new_full((b, 1, 32), m.cfg.mask_id)
        start = prefix.size(1)
        y[:, 0, :start] = prefix
        rot = m.rotation(y, offset)
        plan, bank, *_ = m.prepare(y, rot, False, False, state, seeds=ctx.seeds, read_only=True)
        for k in range(start, min(32, start + n - j)):
            t = y.new_full((b, 1), 1 if m.cfg.decoder == "ar" else 4 - k // 8)
            h, _, mass = m.denoise(y, t, rot, plan, bank)
            logits = m.score_slots(h, bank, (slice(None), 0, k))
            if not (torch.isfinite(logits).all() and torch.isfinite(mass).all()):
                raise RuntimeError("nonfinite predictions")
            losses.append(F.cross_entropy(logits, target[:, j], reduction="none"))
            y[:, 0, k] = target[:, j]
            j += 1
        if j < n:
            # Retain the native persistent-latent commit, including any extra lookup.
            state = m.commit(y[:, 0], state, seeds=ctx.seeds)
            offset += 32
            prefix = prefix[:, :0]
    result = torch.stack(losses, 1)
    if not torch.isfinite(result).all():
        raise RuntimeError("nonfinite continuation")
    return result

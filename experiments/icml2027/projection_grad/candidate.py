"""Fuse padding into a fresh FP32 cast for each streamed vocabulary gradient."""

from collections import Counter

import torch
from torch.nn import functional as F

from stream_cast import candidate as cast


class _CastAndPad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, full, payload, witness):
        cast.require(
            full.device.type == payload.device.type == "cpu"
            and full.ndim == payload.ndim == 2
            and full.dtype == torch.float32
            and payload.dtype == torch.bfloat16
            and full.requires_grad
            and not payload.requires_grad
            and full.is_contiguous()
            and payload.is_contiguous()
            and 0 < payload.size(0) < full.size(0)
            and 0 < payload.size(1) == full.size(1),
            "expected CPU FP32 table with a detached BF16 prefix",
        )
        ctx.shape = full.shape
        ctx.witness = witness
        return payload

    @staticmethod
    def backward(ctx, grad):
        cast.require(
            not torch.is_grad_enabled() and grad.dtype == torch.bfloat16,
            "first-order BF16 derivative required",
        )
        # No FP32 prefix temporary and no zero-fill of the active rows. Distinct
        # storage on every call keeps additions and tied embedding use in autograd.
        out = grad.new_empty(ctx.shape, dtype=torch.float32)
        out[: len(grad)].copy_(grad)
        out[len(grad) :].zero_()
        ctx.witness["backward"] += 1
        return out, None, None


class _Head:
    def __init__(self, cfg):
        super().__init__(cfg)
        self.witness = Counter()

    def _ce(self, h, y, cache=None):
        cast.require(self._lease is not None and cache is None, "requires a streamed row")
        # Keep the original lease, including its identity and checkpoint checks.
        # Its active slice is needed only for the first detached payload.
        _, payload = self._lease.projection(self, h)
        master = self.table.weight
        source = master.view_as(master)
        reduced = F.linear(h, self.projection.weight.T)
        table = _CastAndPad.apply(source, payload, self.witness)
        return F.cross_entropy(F.linear(reduced, table).float(), y, reduction="none")


class Research(_Head, cast.Research):
    """Research head only for the generated CPU comparison."""


class Conventional(_Head, cast.Conventional):
    """Equivalent control head."""

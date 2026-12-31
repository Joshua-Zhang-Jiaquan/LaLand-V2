"""Experimental ordered first-order FP32 accumulation on generated CPU tensors."""

import torch
from stream_cast.candidate import require


class Link(torch.autograd.Function):
    """Forward views share the original storage. Each VJP owns a fresh FP32 result."""

    @staticmethod
    def forward(ctx, master, payload, witness):
        require(
            master.device.type == payload.device.type == "cpu"
            and master.ndim == payload.ndim == 2
            and master.dtype == torch.float32
            and payload.dtype == torch.bfloat16
            and master.requires_grad
            and not payload.requires_grad
            and master.is_contiguous()
            and payload.is_contiguous()
            and 0 < len(payload) < len(master)
            and 0 < payload.size(1) == master.size(1)
            and master.untyped_storage().data_ptr() != payload.untyped_storage().data_ptr(),
            "expected a CPU FP32 table and detached BF16 prefix",
        )
        ctx.set_materialize_grads(False)
        ctx.shape = master.shape
        ctx.active = len(payload)
        ctx.witness = witness
        return master, payload

    @staticmethod
    def backward(ctx, later, tile):
        require(
            not torch.is_grad_enabled()
            and tile is not None
            and tile.device.type == "cpu"
            and tile.dtype == torch.bfloat16
            and tile.shape == (ctx.active, ctx.shape[1])
            and (
                later is None
                or (
                    later.device.type == "cpu"
                    and later.dtype == torch.float32
                    and later.shape == ctx.shape
                )
            ),
            "expected one first-order BF16 tile gradient",
        )
        out = tile.new_empty(ctx.shape, dtype=torch.float32)
        active = ctx.active
        if later is None:
            out[:active].copy_(tile)
            out[active:].zero_()
        else:
            torch.add(later[:active], tile, out=out[:active])
            out[active:].copy_(later[active:])
        ctx.witness["backward"] += 1
        return out, None, None

"""Packed vocabulary projection with a single reusable reduced-precision copy."""

import torch


class _CastView(torch.autograd.Function):
    """Recycle a forward cast while retaining per-chunk FP32 gradient accumulation.

    Reusing a single differentiable BF16 tensor would instead reduce the gradients
    of different CE chunks in BF16. Each view here has its own backwards cast.
    """

    @staticmethod
    def forward(ctx, source, cached):
        ctx.dtype = source.dtype
        return cached

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.dtype), None


def cache(table):
    if table.dtype == torch.float32 and torch.is_autocast_enabled(table.device.type):
        dtype = torch.get_autocast_dtype(table.device.type)
        if dtype == torch.bfloat16:
            return table, table.detach().to(dtype)
    return None


def view(pair):
    return _CastView.apply(*pair)

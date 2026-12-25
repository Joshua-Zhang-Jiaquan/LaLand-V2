"""Training-only FP8 projections. Only the test reference permits CPU matmuls."""

from collections import Counter
from contextlib import contextmanager
from types import MethodType

import torch
from laland.muir import Muir
from torch.nn import functional as F

FWD = torch.float8_e4m3fn
BWD = torch.float8_e5m2


def quantize(t, dtype):
    limit = torch.finfo(dtype).max
    scale = t.detach().abs().amax().float().clamp_min(1e-12) / limit
    q = (t.float() / scale).clamp_(-limit, limit).to(dtype)
    return q.contiguous(), scale


def product(a, b, sa, sb, reference):
    # Both arguments start in row-major order. The kernel computes A @ B.T.
    if reference:
        if a.is_cuda:
            raise ValueError("CPU reference only")
        return ((a.float() * sa) @ (b.float() * sb).T).bfloat16()
    if not a.is_cuda or not b.is_cuda:
        raise RuntimeError("Requires CUDA FP8 kernels")
    return torch._scaled_mm(
        a, b.T, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16, use_fast_accum=False
    )


class FP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, counters, reference):
        with torch.autocast(x.device.type, enabled=False):
            x2 = x.reshape(-1, x.size(-1))
            pad = (-x2.size(0)) % 16
            qx, sx = quantize(F.pad(x2, (0, 0, 0, pad)) if pad else x2, FWD)
            qw, sw = quantize(w, FWD)
            y = product(qx, qw, sx, sw, reference)
            ctx.save_for_backward(qx, qw, sx, sw)
            ctx.shape, ctx.pad, ctx.types = x.shape, pad, (x.dtype, w.dtype)
            ctx.counters, ctx.reference = counters, reference
            counters["forward"] += 1
            counters["padded_rows"] += pad
            return y[: len(x2)].reshape(*x.shape[:-1], w.size(0))

    @staticmethod
    def backward(ctx, grad):
        with torch.autocast(grad.device.type, enabled=False):
            qx, qw, sx, sw = ctx.saved_tensors
            g = grad.reshape(-1, grad.size(-1))
            qg, sg = quantize(F.pad(g, (0, 0, 0, ctx.pad)) if ctx.pad else g, BWD)
            dx = product(qg, qw.T.contiguous(), sg, sw, ctx.reference)
            dw = product(qg.T.contiguous(), qx.T.contiguous(), sg, sx, ctx.reference)
            ctx.counters["backward"] += 2
            return dx[: len(g)].reshape(ctx.shape).to(ctx.types[0]), dw.to(ctx.types[1]), None, None


def projections(pair):
    for block in pair.modules():
        if isinstance(block, Muir):
            yield from (block.qkv, block.out, block.ff[1], block.ff[3])


@contextmanager
def fp8_training(pair, *, reference=False, min_rows=256):
    """Keep original parameter objects, state dict names, DDP buckets and Adam moments."""
    stats = Counter()
    layers = list(projections(pair))
    if not layers or any(
        layer.bias is not None
        or layer.in_features % 16
        or layer.out_features % 16
        or "forward" in vars(layer)
        for layer in layers
    ):
        raise ValueError("Unexpected projection layout")
    if reference != (next(pair.parameters()).device.type == "cpu"):
        raise ValueError("Wrong training backend")

    def run(layer, x):
        if not layer.training or x.numel() // x.size(-1) < min_rows:
            if layer.training:
                stats["small"] += 1
            return F.linear(x, layer.weight)
        return FP8Linear.apply(x, layer.weight, stats, reference)

    try:
        for layer in layers:
            layer.forward = MethodType(run, layer)
        yield stats
    finally:
        for layer in layers:
            del layer.forward


def smoke(device):
    """Exercise actual kernels on every worker, including an unaligned sequence length."""
    gen = torch.Generator(device=device).manual_seed(42)
    x = torch.randn(259, 768, device=device, generator=gen, requires_grad=True)
    w = torch.randn(256, 768, device=device, generator=gen, requires_grad=True)
    grad = torch.randn(259, 256, device=device, generator=gen, dtype=torch.bfloat16)
    counters = Counter()
    y = FP8Linear.apply(x, w, counters, False)
    dx, dw = torch.autograd.grad(y, (x, w), grad)
    errors = []
    for a, b in [(y, x @ w.T), (dx, grad.float() @ w), (dw, grad.float().T @ x)]:
        errors.append(float((a.float() - b).norm() / b.norm()))
    if not all(0 <= err < 0.12 for err in errors) or counters["backward"] != 2:
        raise RuntimeError(f"FP8 kernel smoke failed {errors}")
    return errors

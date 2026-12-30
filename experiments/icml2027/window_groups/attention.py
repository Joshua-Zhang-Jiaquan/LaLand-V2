"""Explicit grouped-window calls and the frozen rolling cache in a private binding."""

from contextlib import nullcontext
from functools import partial

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from confirmation_training.binding import bind
from controls import attention as original
from .geometry import layout


def banded(q, k, v, window, tile, *, group):
    """Group disjoint query tiles. Keep a single overlap reduction per K and V."""
    if not all(x.ndim == 4 and x.device == q.device and x.dtype == q.dtype for x in (q, k, v)):
        raise ValueError("expected matching device and dtype on rank-four tensors")
    b, h, n, d = q.shape
    if k.shape != v.shape or k.size(0) != b or k.size(3) != d:
        raise ValueError("incompatible keys or values")
    cpu = q.device.type == "cpu"
    if (cpu and q.dtype not in (torch.float32, torch.float64, torch.bfloat16)) or (
        not cpu and (not q.is_cuda or q.dtype != torch.bfloat16)
    ):
        raise ValueError("expected CPU floating reference or CUDA BF16")
    plan = layout(
        b, h, k.size(1), n, d, k.size(2), window, tile, group, itemsize=q.element_size(), cpu=cpu
    )
    if plan is None:
        return original.sdpa(q, k, v)

    def blocks(x):
        # Split disjoint tile indices on a single overlapping unfold. Its backward
        # reduces all copies of each source token together, across group boundaries.
        history = F.pad(x, (0, 0, plan.pad, plan.tail))
        tiles = history.unfold(2, plan.width, tile).transpose(-1, -2)
        return tiles.split(group, dim=2)

    def pack(x):
        return x.transpose(1, 2).flatten(0, 1)

    queries = F.pad(q, (0, 0, 0, plan.tail)).unflatten(2, (-1, tile)).split(group, dim=2)
    keys, values = blocks(k), blocks(v)
    qi = torch.arange(tile, device=q.device)[:, None]
    ki = torch.arange(plan.width, device=q.device)
    band = (ki >= qi) & (ki < qi + window)
    chunks = []
    # The grouped CUDA path must fail if the reviewed fused backend cannot run.
    with nullcontext() if cpu else sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        for i, (qq, kk, vv) in enumerate(zip(queries, keys, values, strict=True)):
            count = qq.size(2)
            start = i * group
            offsets = torch.arange(start, start + count, device=q.device) * tile
            mask = band[None] & (ki[None, None, :] + offsets[:, None, None] >= plan.pad)
            mask = mask[None, :, None].expand(b, -1, -1, -1, -1).flatten(0, 1)
            y = F.scaled_dot_product_attention(
                pack(qq), pack(kk), pack(vv), attn_mask=mask, enable_gqa=h != k.size(1)
            )
            chunks.append(y.unflatten(0, (b, count)).transpose(1, 2).flatten(2, 3))
    return torch.cat(chunks, dim=2)[:, :, :n]


def exact(q, k, v, past, c, *, group):
    """Re-use the native exact cache wrapper, keeping its module globals intact."""
    if c.family != "window":
        raise ValueError("window control required")
    if k.shape != v.shape or q.size(2) != k.size(2):
        raise ValueError("cache append requires matching new rows")
    if past is not None:
        if (
            not all(
                torch.is_tensor(x)
                and x.ndim == 4
                and x.device == k.device
                and x.dtype == k.dtype
                and x.shape[:2] == k.shape[:2]
                and x.size(-1) == k.size(-1)
                and 0 < x.size(2) < c.window
                for x in (past.keys, past.values)
            )
            or past.keys.shape != past.values.shape
        ):
            raise ValueError("invalid sliding cache")
    call = bind(original.exact, banded=partial(banded, group=group))
    return call(q, k, v, past, c)

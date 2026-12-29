"""Causal grouped-query controls. All incremental keys correspond to clean tokens."""

from contextlib import nullcontext
from typing import NamedTuple

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right

import model as block


class LayerCache(NamedTuple):
    keys: object = None
    values: object = None
    state: object = None
    prior: object = None
    partial_k: object = None
    partial_v: object = None


def sdpa(q, k, v):
    """Avoid materializing a quadratic mask. CUDA large requests require fused SDPA."""
    m, n = q.size(-2), k.size(-2)
    if m > n:
        raise ValueError("causal queries exceed visible key length")
    # In particular, do not silently materialize a full 16K attention matrix.
    fused = q.is_cuda and m * n > (1 << 20)
    scope = (
        sdpa_kernel(
            [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION]
        )
        if fused
        else nullcontext()
    )
    with scope:
        # On cached multi-token appends the triangular mask must align to the
        # right side of the keys. Plain is_causal=True would instead align left.
        bias = causal_lower_right(m, n) if 1 < m < n else None
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, is_causal=(m == n), enable_gqa=(q.size(1) != k.size(1))
        )


def banded(q, k, v, window, tile):
    """Exact sliding-window SDPA with at most window+tile-1 keys per query tile."""
    b, h, n, d = q.shape
    if k.size(2) <= window:
        return sdpa(q, k, v)
    past = k.size(2) - n
    # The retained cache contains at most window-1 earlier tokens.
    pad = window - 1 - past
    if pad < 0:
        raise ValueError("invalid sliding cache")
    tail = (-n) % tile
    width = window + tile - 1

    def views(x):
        # [B, Hkv, tiles, width, D], with the overlapping history as a view.
        return F.pad(x, (0, 0, pad, tail)).unfold(2, width, tile).transpose(-1, -2)

    keys, values = views(k), views(v)
    queries = F.pad(q, (0, 0, 0, tail)).unflatten(2, (-1, tile))
    qi = torch.arange(tile, device=q.device)
    ki = torch.arange(width, device=q.device)
    band = (ki >= qi[:, None]) & (ki < qi[:, None] + window)
    chunks = []
    # Bound the fallback math backend's transient score allocation per call.
    group = max(1, (1 << 24) // (b * h * tile * width))
    for start in range(0, queries.size(2), group):
        end = min(start + group, queries.size(2))
        offsets = torch.arange(start, end, device=q.device) * tile
        mask = band[None, :, :] & (ki[None, None, :] + offsets[:, None, None] >= pad)
        mask = mask[None, :, None].expand(b, -1, -1, -1, -1).flatten(0, 1)

        def packed(x):
            return x[:, :, start:end].transpose(1, 2).flatten(0, 1)

        out = F.scaled_dot_product_attention(
            packed(queries), packed(keys), packed(values), attn_mask=mask, enable_gqa=h != k.size(1)
        )
        chunks.append(out.unflatten(0, (b, end - start)).transpose(1, 2).flatten(2, 3))
    return torch.cat(chunks, 2)[:, :, :n]


class DenseHistory(NamedTuple):
    """Immutable training cache. Prefixes share their payload without a persistent cat."""

    chunks: tuple

    @staticmethod
    def pieces(x):
        if x is None:
            return ()
        return x.chunks if isinstance(x, DenseHistory) else (x,)


def exact(q, k, v, past, c):
    if c.family == "dense":
        ks = DenseHistory.pieces(None if past is None else past.keys)
        vs = DenseHistory.pieces(None if past is None else past.values)
        # Concatenate only for this SDPA call. Checkpoint recomputes both temporaries.
        keys = torch.cat((*ks, k), 2) if ks else k
        values = torch.cat((*vs, v), 2) if vs else v
        if torch.is_grad_enabled():
            # The rotated keys own their storage. Raw values alias the packed QKV.
            piece = v.clone(memory_format=torch.contiguous_format)
            cache = LayerCache(DenseHistory((*ks, k)), DenseHistory((*vs, piece)))
        else:
            # Preserve the contiguous inference cache, including the first append.
            if not vs:
                values_cache = v.clone(memory_format=torch.contiguous_format)
            else:
                values_cache = values
            cache = LayerCache(keys, values_cache)
        return sdpa(q, keys, values), cache
    if past is not None:
        k, v = torch.cat((past.keys, k), 2), torch.cat((past.values, v), 2)
    y = banded(q, k, v, c.window, c.tile)
    keep = c.window - 1
    return y, LayerCache(k[:, :, -keep:].clone(), v[:, :, -keep:].clone())


def blocks(x):
    """[B,H,N,D] to [B,S,H,32,D] after caller padding."""
    return x.unflatten(2, (-1, 32)).transpose(1, 2)


def flatten(x, n, skip=0):
    return x.transpose(1, 2).flatten(2, 3)[:, :, skip : skip + n]


def linear(q, k, v, past):
    """Inclusive normalized causal positive-feature attention, in 32-token tiles."""
    n, h = k.size(2), k.size(1)
    tail = (-n) % 32
    with block.fp32(q):
        q, k, v = [blocks(F.pad(x, (0, 0, 0, tail))) for x in (q, k, v)]
        kf = block.phi(k)
        if tail:
            valid = (torch.arange(n + tail, device=k.device) < n).view(1, -1, 1, 32, 1)
            kf = kf * valid
        va = block.append_one(v)
        per = kf.transpose(-1, -2) @ va
        initial = torch.zeros_like(per[:, :1]) if past is None else past.state
        accum = torch.cat((initial, per), 1).cumsum(1)
        qf = block.phi(block.gq(q, h))
        local = qf @ kf.transpose(-1, -2)
        causal = (
            torch.ones(32, 32, dtype=torch.bool, device=q.device).tril().repeat(q.size(2) // h, 1)
        )
        raw = qf @ accum[:, :-1] + local.masked_fill(~causal, 0.0) @ va
        y = (raw[..., :-1] / raw[..., -1:].clamp_min(1e-12)).reshape_as(q)
    return flatten(y, n).to(q.dtype), LayerCache(state=accum[:, -1:].clone())

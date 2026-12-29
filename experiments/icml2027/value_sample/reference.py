"""Independent FP64 positive omission for one CPU row of additive memory.

At 1,024 pages, two heads and width 64 the page sums take at most 130 MiB
and the 32-page summaries at most 4.0625 MiB. Other temporaries are tile-local
or one matrix. Consume results incrementally to bound caller-owned storage.
"""

import math

import torch


_TILE = 32
_TOKENS = 16
_DTYPES = (torch.float32, torch.bfloat16)


def _validate(k, v, pos, chosen):
    if not all(
        isinstance(x, torch.Tensor) and x.device.type == "cpu" and x.layout == torch.strided
        for x in (k, v, pos, chosen)
    ):
        raise ValueError("expected strided CPU tensors")
    if (
        k.ndim != 4
        or k.shape != v.shape
        or not k.size(1)
        or k.size(2) != _TOKENS
        or not k.size(3)
        or k.dtype not in _DTYPES
        or v.dtype not in _DTYPES
    ):
        raise ValueError("expected FP32 or BF16 K and V with shape [P,H,16,D]")
    if (
        pos.dtype != torch.long
        or pos.ndim != 1
        or chosen.dtype != torch.long
        or chosen.shape != (pos.numel(), 2)
    ):
        raise ValueError("expected int64 positions [S] and selections [S,2]")

    queries = []
    previous = -1
    for p, pair in zip(pos.tolist(), chosen.tolist(), strict=True):
        if not previous < p <= len(k) or p % 2:
            raise ValueError("positions must be strictly increasing even page boundaries")
        stop = max(0, p - 1)  # leave out automatic recency
        omit = sorted(i for i in pair if i != -1)
        if len(set(omit)) != len(omit) or any(i < 0 or i >= stop for i in omit):
            raise ValueError("selected pages must be distinct and strictly older than recency")
        queries.append((*omit, stop))
        previous = p
    for x in (k, v):
        for start in range(0, len(x), _TILE):
            if not torch.isfinite(x[start : start + _TILE]).all():
                raise ValueError("nonfinite K or V")
    return queries


@torch.no_grad()
@torch.autocast("cpu", enabled=False)
def _tables(k, v, count):
    """Keep individual writes and one sum per complete tile, all in FP64."""
    _, h, _, d = k.shape
    shape = (h, 2 * d, d + 1)
    pages = torch.empty((count, *shape), device="cpu", dtype=torch.float64)
    tiles = pages.new_empty((count // _TILE, *shape))
    for start in range(0, count, _TILE):
        stop = min(start + _TILE, count)
        keys = k[start:stop].double().flatten(0, 1)
        values = v[start:stop].double().flatten(0, 1)
        features = torch.cat((keys.softmax(-1), (-keys).softmax(-1)), -1)
        features.mul_(math.sqrt(d / 2))
        extended = torch.cat((values, torch.ones_like(values[..., :1])), -1)
        slab = pages[start:stop]
        torch.bmm(features.transpose(1, 2), extended, out=slab.flatten(0, 1))
        if len(slab) == _TILE:
            torch.sum(slab, dim=0, out=tiles[start // _TILE])
    return pages, tiles


def _add(state, pages, tiles, start, stop):
    """Accumulate [start, stop) from at most two edge slices and full interior tiles."""
    left = min(stop, ((start + _TILE - 1) // _TILE) * _TILE)
    right = max(left, (stop // _TILE) * _TILE)
    if start < left:
        state.add_(pages[start:left].sum(0))
    if left < right:
        state.add_(tiles[left // _TILE : right // _TILE].sum(0))
    if right < stop:
        state.add_(pages[right:stop].sum(0))


def states(k, v, pos, chosen):
    """Yield an independent [H,2D,D+1] state for each even page boundary p.

    Inputs are CPU K/V [P,H,16,D] and int64 positions [S] and page IDs [S,2].
    A -1 slot is empty. Only pages 0 through p-2 outside the selected pair
    contribute. Each sum omits pages directly, including when values are signed.
    """
    queries = _validate(k, v, pos, chosen)
    if not queries:
        return
    pages, tiles = _tables(k, v, queries[-1][-1])
    for cuts in queries:
        state = pages.new_zeros(pages.shape[1:])
        start = 0
        for stop in cuts:
            _add(state, pages, tiles, start, stop)
            start = stop + 1
        yield state

"""Synthetic reference checks only. Never open training data or an evaluation panel."""

import hashlib
import math

import numpy as np
import torch
from iterative.comparison import EXTENDED, NATIVE, check
from torch.nn import functional as F

from .runtime import advance, complete

TIERS = (NATIVE, EXTENDED)
# A different grid for the fresh pass changes every terminal prefill boundary.
CACHED, FRESH, TILE = 2048, 1536, 128
SMOKE, DECODE = 258, 2
LIMITS = dict(max_abs=0.5, rms=0.05, total_variation=0.02)


def synthetic(cap, positions):
    """Deterministic ordinary token IDs. Distinct streams at native and extended limits."""
    check(
        type(cap) is int and cap in TIERS and type(positions) is int and 4096 <= positions <= cap,
        "invalid position count",
    )
    data = hashlib.shake_256(f"qwen-text-check-v1/{cap}".encode()).digest(positions * 2)
    return torch.from_numpy(np.frombuffer(data, dtype="<u2").astype("int64") + 256)


def sizes(length, chunk, decode):
    remaining = length - decode
    while remaining:
        n = min(remaining, chunk)
        if 0 < remaining - n < 4:
            n -= 4  # The terminal fresh block includes both decode positions.
        yield n
        remaining -= n
    yield from (1 for _ in range(decode))


def selected(length):
    return (129 if length == SMOKE else CACHED + 1, length - 2, length - 1, length)


def _scan(net, head, ids, *, chunk, decode, direct=False):
    """Release this pass's cache before starting another. Save only sampled CPU rows."""
    length, cache, start = len(ids), None, 0
    rows = []
    for width in sizes(length, chunk, decode):
        tokens = ids[start : start + width][None].to(head.device)
        h, cache = advance(net, tokens, cache, use_cache=not direct)
        complete(h.shape == (width, head.shape[1]), "truncated hidden states")
        end = start + width
        if direct:
            check(start == 0 and end == length and cache is None, "expected uncached pass")
        else:
            complete(cache is not None and cache.get_seq_length() == end, "truncated cache")
        ok = torch.ones((), device=h.device, dtype=torch.bool)
        for hidden in h.split(TILE):
            logits = F.linear(hidden, head)
            ok.logical_and_(torch.isfinite(logits).all())
            for pos in selected(length):
                if start < pos <= start + len(hidden):
                    rows.append(logits[pos - start - 1].float().cpu().clone())
            start += len(hidden)
            del logits
        check(bool(ok), "non-finite logits")
    complete(start == length and len(rows) == len(selected(length)), "incomplete scan")
    return torch.stack(rows)


def parity(row):
    return row.get("same_greedy") is True and all(
        type(row[k]) in (int, float) and math.isfinite(row[k]) and 0 <= row[k] <= limit
        for k, limit in LIMITS.items()
    )


@torch.inference_mode()
def compare(net, head, ids, assigned):
    """Check every output for finiteness. Compare sampled logits and assigned-ID decisions."""
    n = len(ids)
    smoke = n == SMOKE
    check((smoke or n >= 4096) and 1 < assigned <= len(head), "invalid probe")
    a = _scan(net, head, ids, chunk=128 if smoke else CACHED, decode=DECODE)
    b = _scan(net, head, ids, chunk=n if smoke else FRESH, decode=0, direct=smoke)
    delta = a.double() - b.double()
    x, y = a[:, :assigned].double(), b[:, :assigned].double()
    check((x.std(1) > 0).all() and (y.std(1) > 0).all(), "degenerate output")
    return dict(
        positions=n,
        sampled=list(selected(n)),
        finite_logits_per_pass=n * len(head),
        max_abs=delta.abs().max().item(),
        rms=delta.square().mean(1).sqrt().max().item(),
        total_variation=((x.softmax(1) - y.softmax(1)).abs().sum(1).max() * 0.5).item(),
        same_greedy=bool(torch.equal(x.argmax(1), y.argmax(1))),
    )

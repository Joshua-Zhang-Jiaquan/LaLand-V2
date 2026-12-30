"""Fixed-span counterfactual for the frozen additive S17 read.

Counts use absolute 16-token page IDs. The sum of the 2D mass coordinates per
head must equal tokens * sqrt(2D), within 2e-5 absolute and relative tolerance.
Direct sums must be nonnegative. For an FP32 difference we allow roundoff of
2e-6 plus 32 FP32 epsilons times the original coordinate magnitude. Nonempty
backgrounds retain their measured values. Only an empty background is zeroed.
"""

import math

import torch

import model as block
from architecture import memory, network

PAGE = 16
COUNT_ATOL = COUNT_RTOL = 2e-5
ROUND_ATOL = 2e-6
ROUND_RTOL = 32 * 2.0**-23


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _archive(keys, values, start):
    _require(type(start) is int and start >= 0, "expected an absolute page cutoff")
    _require(
        keys.chunks and values.chunks and keys.start == values.start == 0,
        "need the complete retained K/V archives",
    )
    stop = keys.size(1)
    _require(values.size(1) == stop and start <= stop, "inconsistent archive bounds")
    first = keys.chunks[0]
    _require(first.ndim == 5, "expected K/V pages")
    b, _, h, _, d = first.shape
    _require(min(b, h, d) > 0, "empty K/V geometry")
    for pages in (keys, values):
        for x in pages.chunks:
            _require(
                x.ndim == 5
                and x.size(0) == b
                and x.shape[2:] == (h, PAGE, d)
                and (x.size(1) > 0 or stop == 0)
                and x.device.type == "cpu"
                and x.dtype == pages.chunks[0].dtype
                and x.dtype in (torch.bfloat16, torch.float32),
                "inconsistent CPU K/V chunks",
            )
    return b, stop, h, d


def _span(pages, start):
    # Slice the first overlapping chunk before any concatenation. Distant
    # pages and the caller's previously accumulated state never enter the sum.
    chunks = []
    offset = 0
    for x in pages.chunks:
        end = offset + x.size(1)
        if end > start:
            chunks.append(x[:, max(start - offset, 0) :])
        offset = end
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, 1)


def _state(x, shape, tokens):
    _require(
        x.shape == shape
        and x.dtype == torch.float32
        and x.device.type == "cpu"
        and torch.isfinite(x).all(),
        "invalid FP32 additive state",
    )
    mass = x[..., -1]
    _require((mass >= 0).all(), "negative direct feature mass")
    _count(mass, tokens)


def _count(mass, tokens):
    # phi(k) concatenates two normalized softmaxes, each scaled by sqrt(D/2).
    observed = mass.sum(-1, dtype=torch.float64)
    expected = tokens.double()[..., None] * math.sqrt(mass.size(-1))
    _require(
        torch.isclose(observed, expected, rtol=COUNT_RTOL, atol=COUNT_ATOL).all(),
        "additive feature mass disagrees with token count",
    )


def recent(past: network.Carry, start: int) -> network.Carry:
    """Rebuild the plan and pre-recency states directly from [start, prefix)."""
    _require(
        isinstance(past, network.Carry) and past.history is None and past.delay is None,
        "need an additive carry without gates or eviction",
    )
    b, stop, h, d = _archive(past.keys, past.values, start)
    shape = (b, 1, h, 2 * d, d + 1)
    n = stop - start
    if n:
        k, v = _span(past.keys, start), _span(past.values, start)
        _require(k.size(1) == v.size(1) == n, "wrong recent span")
        per = block.state_of(k, v)
        # The same FP32 additive scan as memory.scan. Keep only its last
        # two boundaries, also for an odd-length or single-page span.
        sums = memory.advance(torch.zeros_like(per[:, :1]), per, None)
        prior, full = sums[:, -2:-1].clone(), sums[:, -1:].clone()
    else:
        prior = torch.zeros(shape, dtype=torch.float32)
        full = torch.zeros_like(prior)
    tokens = torch.full((b, 1), n * PAGE, dtype=torch.long)
    _state(full, shape, tokens)
    _state(prior, shape, (tokens - PAGE).clamp_min(0))
    return past._replace(full=full, prior=prior)


def partition(scan, pos, chosen, keys, values, mode, disable_sparse=False, *, start):
    """Use the original exact pages and correct only writes present in scan.old."""
    _require(
        mode == "surviving"
        and type(disable_sparse) is bool
        and scan.history is None
        and scan.log_at_read is None
        and scan.delay is None
        and scan.evicted is None,
        "only the frozen additive surviving correction is supported",
    )
    b, stop, h, d = _archive(keys, values, start)
    _require(
        pos.dtype == torch.long
        and pos.device.type == "cpu"
        and pos.ndim == 1
        and pos.numel() > 0
        and ((pos >= start) & (pos <= stop)).all(),
        "query outside the visible span",
    )
    s = pos.numel()
    _require(
        chosen.shape == (b, s, 2) and chosen.dtype == torch.long and chosen.device.type == "cpu",
        "expected two absolute page slots per query",
    )
    latest = (pos - 1)[None, :, None].expand(b, -1, -1)
    _require(
        ((chosen == -1) | ((chosen >= 0) & (chosen < latest))).all(),
        "historical pages must precede recency",
    )
    _require(
        ~((chosen[..., 0] >= 0) & (chosen[..., 0] == chosen[..., 1])).any(),
        "duplicate historical page",
    )

    shape = (b, s, h, 2 * d, d + 1)
    visible = (pos - start)[None].expand(b, -1)
    _state(scan.full, shape, visible * PAGE)
    old_pages = (visible - 1).clamp_min(0)
    _state(scan.old, shape, old_pages * PAGE)

    ids = torch.cat((latest, chosen), -1)
    if disable_sparse:
        ids = torch.full_like(ids, -1)
    valid = block.valid_tokens(ids, PAGE)
    if stop:
        rk, rv = keys.token_read(ids), values.token_read(ids)
    else:
        rk, rv = (a.chunks[0].new_zeros((b, s, h, 3 * PAGE, d)) for a in (keys, values))
    _require(torch.isfinite(rk).all() and torch.isfinite(rv).all(), "nonfinite exact K/V")
    if disable_sparse:
        return scan.full, rk, rv, valid, visible * PAGE

    # Recency remains exact even at p == start. It is then outside the span.
    # Verify the exclusive old state before the older promotions are removed.
    member = ids >= start
    latest_write = block.state_of(
        rk[:, :, :, :PAGE], rv[:, :, :, :PAGE], member[:, :, :1].expand(-1, -1, PAGE)
    )
    error = (scan.full - (scan.old + latest_write)).abs()
    scale = scan.old.abs() + latest_write.abs()
    _require(
        (error <= ROUND_ATOL + ROUND_RTOL * scale).all(),
        "full and prior states disagree on the latest write",
    )

    # Keep validity for every exact lane. The independent correction mask
    # excludes a distant page from subtraction even when its exact lane is valid.
    promoted = member[:, :, 1:]
    correction = promoted.repeat_interleave(PAGE, -1)
    removed = block.state_of(rk[:, :, :, PAGE:], rv[:, :, :, PAGE:], correction)
    bg = (visible - member.sum(-1)) * PAGE
    _require(
        (bg >= 0).all() and torch.equal(bg, old_pages * PAGE - correction.sum(-1)),
        "inconsistent background membership",
    )
    state = scan.old - removed
    mass = state[..., -1]
    tolerance = ROUND_ATOL + ROUND_RTOL * scan.old[..., -1].abs()
    _require(
        torch.isfinite(state).all() and (mass >= -tolerance).all(),
        "invalid corrected background mass",
    )
    _require(
        ((bg > 0)[..., None, None] | (mass.abs() <= tolerance)).all(),
        "nonempty residual at an empty boundary",
    )
    state = torch.where((bg > 0)[..., None, None, None], state, 0.0)
    _count(state[..., -1], bg)
    return state, rk, rv, valid, bg

"""Two causal page pairs from one native lexical diagnostic. Outputs use absolute IDs."""

import torch

from architecture import lexical


@torch.no_grad()
def pairs(candidates, pos, *, start):
    """Filter all 62 native ranked lanes to an aligned suffix and repair fallbacks.

    candidates comes from lexical.lookup or prepare diagnostics. pos gives each
    query's absolute page, start the fixed first eligible page of the suffix.
    """
    lanes = lexical.CANDIDATES
    if (
        type(start) is not int
        or start < 0
        or start % 2
        or start >= lexical.MAX_PAGES
        or not isinstance(candidates, torch.Tensor)
        or candidates.ndim != 3
        or not candidates.size(0)
        or candidates.size(2) != lanes
        or candidates.dtype != torch.long
        or not isinstance(pos, torch.Tensor)
        or pos.dtype != torch.long
        or pos.shape != (candidates.size(1),)
        or not pos.numel()
        or pos.device != candidates.device
    ):
        raise ValueError("expected absolute even scope and complete lexical candidates")
    valid = candidates >= 0
    lexical._require(
        ((pos >= start) & (pos <= lexical.MAX_PAGES - 2) & (pos % 2 == 0)).all()
        & ((pos[1:] - pos[:-1]) == 2).all()
        & ((candidates == -1) | (valid & (candidates < pos[None, :, None] - 1))).all()
        & (~valid[..., 1:] | valid[..., :-1]).all()
        & (valid[..., 0] == (pos >= 2)).all()
        & (valid[..., 1] == (pos >= 4)).all(),
        "unaligned or noncausal lexical candidates",
    )
    # Lower original rank wins. Ties at the sentinel are absent in either order.
    rank = torch.arange(lanes, device=pos.device)
    keep = torch.where(candidates >= start, rank, lanes)
    best = keep.topk(2, dim=-1, largest=False, sorted=True).values
    retained = candidates.gather(-1, best.clamp_max(lanes - 1))
    newest = torch.where(pos - 2 >= start, pos - 2, -1)
    prior = torch.where(pos - 3 >= start, pos - 3, -1)
    first = torch.where(best[..., 0] < lanes, retained[..., 0], newest)
    alternate = torch.where(first == newest, prior, newest)
    second = torch.where(best[..., 1] < lanes, retained[..., 1], alternate)
    full = candidates[..., :2].clone()
    lexical._require(
        ((full[..., 1] < 0) | (full[..., 0] != full[..., 1])).all()
        & ((second < 0) | (second != first)).all(),
        "duplicate lexical pair",
    )
    return full, torch.stack((first, second), -1)


@torch.no_grad()
def from_diagnostics(diagnostics, *, offset, start):
    """Use ordinary cycle-four model.prepare diagnostics from blocks starting at offset."""
    if (
        type(offset) is not int
        or not 0 <= offset < lexical.MAX_PAGES
        or offset % 2
        or not isinstance(diagnostics, dict)
        or "lexical" not in diagnostics
        or "force" in diagnostics
        or diagnostics.get("no_sparse")
    ):
        raise ValueError("expected normal lexical diagnostics and absolute page offset")
    ranked, selected = diagnostics.get("candidates"), diagnostics.get("selected")
    if not isinstance(ranked, torch.Tensor) or ranked.ndim != 3:
        raise ValueError("missing full lexical ranking")
    b, s, _ = ranked.shape
    work = diagnostics["lexical"]
    if not isinstance(work, dict):
        raise ValueError("missing lexical work record")
    n = 0 if work.get("sorted_events") == 0 else 2 * s
    if (
        (not n and s != 1)
        or work.get("sorted_events") != b * n * lexical.EVENTS
        or work.get("raw_id_bytes") != b * (offset + n) * lexical.PAGE * 4
    ):
        raise ValueError("offset and lexical archive disagree")
    pos = offset + 2 * torch.arange(s, device=ranked.device)
    full, recent = pairs(ranked, pos, start=start)
    if (
        not isinstance(selected, torch.Tensor)
        or selected.shape != full.shape
        or selected.device != full.device
        or selected.dtype != torch.long
    ):
        raise ValueError("missing selected pair")
    lexical._require((selected == full).all(), "altered native selection")
    return full, recent

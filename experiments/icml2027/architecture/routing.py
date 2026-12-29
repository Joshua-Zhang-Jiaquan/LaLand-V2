"""Detached live selection and separately supervised router scores."""

import math
from typing import NamedTuple

import torch
from torch.nn import functional as F

import model as block
from . import archive
from .memory import coefficients


class RouteLabels(NamedTuple):
    q: torch.Tensor
    route: archive.Pages
    ids: torch.Tensor
    pos: torch.Tensor
    old: torch.Tensor
    recent_k: torch.Tensor
    recent_v: torch.Tensor
    recent_ok: torch.Tensor
    keys: archive.Pages
    values: archive.Pages
    history: object
    log_at_read: object
    state_cost: torch.Tensor


def latest(pos, width, batch):
    ids = pos[:, None] - 2 - torch.arange(width, device=pos.device)
    return ids[None].expand(batch, -1, -1).clamp_min(-1)


def select(c, q, route, pos, indexed, diagnostics):
    """Select based solely on prefix keys. No answer annotations are accepted."""
    b = q.size(0)
    if c.retrieval == "exhaustive" and c.correction != "evicted":
        ids = block.candidates(q, route.dense(), pos, diagnostics)
        if diagnostics is not None:
            coarse = torch.cat(
                (diagnostics["regions"], (pos // 8)[None, :, None].expand(b, -1, -1)), -1
            )
            fine = (8 * coarse[..., None] + torch.arange(8, device=pos.device)).flatten(2)
            candidates = fine.masked_fill((fine < 0) | (fine >= pos[None, :, None] - 1), -1)
    else:
        if c.retrieval == "indexed":
            candidates = indexed
            ids = archive.shortlist(q, route, indexed)
        elif c.retrieval == "recent":
            candidates = latest(pos, 2, b)
            ids = F.pad(candidates, (0, 14), value=-1)
        elif c.retrieval == "none":
            candidates = torch.full((b, pos.numel(), 2), -1, device=q.device, dtype=torch.long)
            ids = F.pad(candidates, (0, 14), value=-1)
        else:
            candidates = latest(pos, c.resident_pages - 1, b).flip(-1)
            ids = archive.shortlist(q, route, candidates)
        if diagnostics is not None:
            diagnostics["regions"] = archive.regions(ids)
    chosen = ids[..., :2]
    if diagnostics is not None:
        if "force" in diagnostics:
            forced = diagnostics["force"].to(device=pos.device)
            if forced.shape != chosen.shape or forced.dtype != torch.long:
                raise ValueError("force requires [batch,blocks,2] torch.long")
            lo = pos - c.resident_pages if c.correction == "evicted" else torch.zeros_like(pos)
            valid = (forced == -1) | (
                (forced >= lo.clamp_min(0)[None, :, None]) & (forced < pos[None, :, None] - 1)
            )
            repeat = (forced[..., 0] == forced[..., 1]) & (forced[..., 0] >= 0)
            if not valid.all() or repeat.any():
                raise ValueError("forced pages must be unique, resident, before recency or -1")
            chosen = forced
        if diagnostics.get("no_sparse") or c.retrieval == "none":
            chosen = torch.full_like(chosen, -1)
        diagnostics.update(candidates=candidates, shortlist=ids, selected=chosen)
    return chosen, ids


@torch.no_grad()
def gain_labels(anchor, ctx, causal):
    """Legacy greedy gain targets with transported diagonal write coefficients."""
    q, k, v, log_c = anchor
    ids = ctx.ids
    with block.fp32(q):
        groups = q.shape[2] // ctx.recent_k.shape[2]
        q = q[:, :, ::groups, ::8].float()
        scale = log_c[:, :, ::groups, ::8].exp()
        qr = block.phi(q)
        r = torch.cat((ctx.recent_k, k), 3).float()
        rv = torch.cat((ctx.recent_v, v), 3)
        active = F.pad(ctx.recent_ok, (0, k.size(3)), value=True)[:, :, None, None, :]
        if causal:
            limit = torch.arange(0, 32, 8, device=q.device) + 16
            active = active & (torch.arange(48, device=q.device) <= limit[:, None])
        a = ((q @ r.transpose(-1, -2)) / math.sqrt(q.size(-1))).exp()
        base = scale * (qr @ ctx.old) + (a * active) @ block.append_one(rv)
        keys = ctx.keys.fetch(ids).transpose(2, 3).float()
        vals = ctx.values.fetch(ids).transpose(2, 3)
        exact = ((q.unsqueeze(3) @ keys.transpose(-1, -2)) / math.sqrt(q.size(-1))).exp()
        weights = coefficients(ctx.history, ctx.log_at_read, ids)
        features = block.phi(keys).transpose(-1, -2)
        if weights is not None:
            features = features * weights.transpose(2, 3)
        approx = scale.unsqueeze(3) * (qr.unsqueeze(3) @ features)
        change = ((exact - approx) @ block.append_one(vals)) * (ids >= 0)[:, :, None, :, None, None]

        def mean(x):
            return x[..., :-1] / x[..., -1:].clamp_min(1e-12)

        target = mean(base + change.sum(3)).unsqueeze(3)

        def error(x):
            return (mean(x) - target).square().mean((2, 4, 5))

        ok = ids >= 0
        first = error(base.unsqueeze(3) + change).masked_fill(~ok, torch.inf).argmin(-1)
        used = torch.arange(ids.size(-1), device=q.device) == first[..., None]
        one = base + (change * used[:, :, None, :, None, None]).sum(3)
        second = error(one.unsqueeze(3) + change).masked_fill(~ok | used, torch.inf).argmin(-1)
        return torch.stack((first, second), -1)


def scores(ctx, ids):
    return (8 * (ctx.q.unsqueeze(2) * ctx.route.fetch(ids)).sum(-1)).masked_fill(ids < 0, -1e9)


def evidence_loss(c, ctx, evidence):
    """Contrast evidence against hard and uniformly spaced negatives.

    Inject missing positives in this loss only. Recent pages already read
    deterministically do not contribute a trivial positive. Streams without
    evidence keep a zero-valued gradient path through both router projections.
    """
    if evidence is None:
        evidence = torch.full_like(ctx.ids[..., :2], -1)
    p = ctx.pos[None, :, None]
    floor = (
        (p - c.resident_pages).clamp_min(0) if c.correction == "evicted" else torch.zeros_like(p)
    )
    positive = evidence.masked_fill((evidence < floor) | (evidence >= p - 1), -1)
    span = (p - 1 - floor).clamp_min(0)
    fallback = floor + span * torch.arange(1, 32, 2, device=p.device) // 32
    fallback = fallback.masked_fill(span < 1, -1).expand(len(ctx.ids), -1, -1)
    ids = torch.cat((positive, ctx.ids, fallback), -1).sort(-1).values
    dup = F.pad(ids[..., 1:] == ids[..., :-1], (1, 0))
    ids = ids.masked_fill(dup, -1)
    gold = (ids >= 0) & (ids[..., None] == positive.unsqueeze(2)).any(-1)
    use = gold.any(-1) & ((ids >= 0) & ~gold).any(-1)
    nll = -(F.log_softmax(scores(ctx, ids).float(), -1) * gold).sum(-1) / gold.sum(-1).clamp_min(1)
    return (nll * use).sum(-1), use.sum(-1)


def losses(c, anchor, ctx, evidence):
    # Return separate numerators and denominators to aggregate across stream cuts.
    zero = ctx.q.new_zeros(ctx.q.size(0))
    gain = valid = target = count = zero
    if c.retrieval in ("exhaustive", "indexed"):
        if c.supervision in ("gain", "both"):
            labels = gain_labels(anchor, ctx, c.decoder == "ar")
            ok = (ctx.ids >= 0).sum(-1) >= 3
            nll = -F.log_softmax(scores(ctx, ctx.ids), -1).gather(-1, labels).mean(-1)
            gain, valid = (nll * ok).sum(-1), ok.sum(-1)
        if c.supervision in ("evidence", "both"):
            target, count = evidence_loss(c, ctx, evidence)
    return gain, valid, target, count

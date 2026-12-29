"""Parameter-free lexical index and exact sparse or corrected hybrid attention."""

import math
from typing import NamedTuple

import torch
from torch.nn import functional as F

import model as block
from architecture import archive, memory
from .attention import LayerCache, blocks, flatten


class Selection(NamedTuple):
    pos: torch.Tensor
    chosen: torch.Tensor
    skip: int
    disable: bool = False
    shuffle: bool = False
    no_linear: bool = False


class Index(NamedTuple):
    keys: object
    buckets: object
    pending: torch.Tensor
    candidates: torch.Tensor
    shortlist: torch.Tensor
    selected: torch.Tensor


def report(index, diagnostics):
    if index is not None and diagnostics is not None:
        diagnostics.update(
            candidates=index.candidates,
            shortlist=index.shortlist,
            selected=index.selected,
            regions=archive.regions(index.shortlist),
        )


@torch.no_grad()
def route(tokens, planes, past, offset, diagnostics=None):
    """One prefix-only selection per block. Query the previous completed page.

    Page keys are normalized means of the tied token embeddings. Neither
    sparse baseline uses labels, a trainable selector or an oracle query.
    """
    b, n, d = tokens.shape
    r = offset % 32
    start = (offset - r) // 16
    if past is not None:
        if past.pending.size(1) != r:
            raise ValueError("inconsistent router cache")
        tokens = torch.cat((past.pending, tokens), 1)
    complete = (r + n) // 32
    pos = start + torch.arange(0, 2 * ((r + n + 31) // 32), 2, device=tokens.device)
    existing = 1 if r else 0
    fresh = pos[existing:]
    pages = None if past is None else past.keys
    index = None if past is None else past.buckets
    if complete:
        means = tokens[:, : 32 * complete].reshape(b, 2 * complete, 16, d).float().mean(2)
        keys = F.normalize(means, dim=-1, eps=1e-6)
        pages = archive.Pages.append(pages, keys)
    if fresh.numel() and pages is not None:
        prev = (fresh - 1)[None, :, None].expand(b, -1, -1)
        q = pages.fetch(prev).squeeze(2)
        codes = archive.hashes(q, planes)
    else:
        codes = None
    if complete:
        candidates, index = archive.lookup(archive.hashes(keys, planes), codes, fresh, start, index)
    elif codes is not None:
        candidates = archive.query_index(codes, fresh, index)
    else:
        candidates = None
    if candidates is None:
        candidates = tokens.new_full((b, fresh.numel(), 64), -1, dtype=torch.long)
        ids = candidates[..., :16]
    else:
        ids = archive.shortlist(q, pages, candidates)
    chosen = ids[..., :2]
    if existing:
        candidates = torch.cat((past.candidates, candidates), 1)
        ids = torch.cat((past.shortlist, ids), 1)
        chosen = torch.cat((past.selected, chosen), 1)
    if diagnostics is None:
        diagnostics = {}
    if "force" in diagnostics:
        override = diagnostics["force"].to(tokens.device)
        if override.shape != chosen.shape or override.dtype != torch.long:
            raise ValueError("force requires two absolute page IDs per block")
        legal = (override == -1) | ((override >= 0) & (override < pos[None, :, None] - 1))
        duplicate = (override[..., 0] == override[..., 1]) & (override[..., 0] >= 0)
        if not legal.all() or duplicate.any():
            raise ValueError("forced pages must be unique and strictly older than recency")
        if existing and not torch.equal(override[:, :1], past.selected):
            raise ValueError("cannot revise an already open block")
        chosen = override
    disable = diagnostics.get("no_sparse", False)
    if disable:
        chosen = torch.full_like(chosen, -1)
    read = Selection(
        pos,
        chosen,
        r,
        disable,
        diagnostics.get("shuffle", False),
        diagnostics.get("no_linear", False),
    )
    if diagnostics.get("_metered"):
        diagnostics["_reads"] = (pos, candidates, chosen, existing, disable)
    pending = tokens[:, complete * 32 :].clone()
    carry = Index(
        pages,
        index,
        pending,
        candidates[:, -1:].clone(),
        ids[:, -1:].clone(),
        chosen[:, -1:].clone(),
    )
    return read, carry


def _append(past, aligned, completed):
    if not completed:
        return past
    # Do not retain a partial future block through a view of the writer output.
    pages = block.pages(aligned[:, :completed])
    if completed < aligned.size(1):
        pages = pages.clone()
    return archive.Pages.append(past, pages)


def sparse(q, k, v, past, selection, gamma, adjusted):
    """Causal local attention plus the same 48 historical slots for both controls."""
    b, h, n, d = q.shape
    r = selection.skip
    if r:
        k = torch.cat((past.partial_k, k), 2)
        v = torch.cat((past.partial_v, v), 2)
    completed = (r + n) // 32
    tail = (-(r + n)) % 32
    partial_k = k[:, :, 32 * completed :].clone()
    partial_v = v[:, :, 32 * completed :].clone()
    qb = blocks(F.pad(q, (0, 0, r, tail)))
    kb = blocks(F.pad(k, (0, 0, 0, tail)))
    vb = blocks(F.pad(v, (0, 0, 0, tail)))
    keys = _append(None if past is None else past.keys, kb, completed)
    values = _append(None if past is None else past.values, vb, completed)
    read_k, read_v = keys, values
    if keys is None:
        empty = kb.new_zeros((b, 1, kb.size(2), 16, d))
        read_k = read_v = archive.Pages((empty,))
    pos, chosen = selection.pos, selection.chosen
    state = prior = background = None
    if gamma is not None:
        per = block.state_of(block.pages(kb), block.pages(vb))
        prev = old = torch.zeros_like(per[:, :1])
        if past is not None:
            prev, old = past.state, past.prior
        acc = torch.cat((prev, per), 1).cumsum(1)
        older = torch.cat((old, acc[:, 1:-2:2]), 1)
        state = acc[:, 2 * completed : 2 * completed + 1].clone()
        prior = acc[:, 2 * completed - 1 : 2 * completed].clone() if completed else old
        scan = memory.Scan(acc[:, :-1:2], older, prior, state, None, None, None, None)
        background, rk, rv, valid, bg = memory.partition(
            scan, pos, chosen, read_k, read_v, "surviving", selection.disable
        )
    else:
        recent = (pos - 1)[None, :, None].expand(b, -1, -1)
        ids = torch.cat((recent, chosen), -1)
        if selection.disable:
            ids = torch.full_like(ids, -1)
        rk, rv = read_k.token_read(ids), read_v.token_read(ids)
        valid = block.valid_tokens(ids, 16)
    if selection.shuffle:
        rv = rv.unflatten(3, (3, 16)).roll(7, 4).flatten(3, 4)
    fraction = q.new_zeros((), dtype=torch.float32)
    with block.fp32(q):
        hk = kb.size(2)
        g = block.gq(qb.float(), hk)
        idx = torch.arange(32, device=q.device)
        visible = (idx[None, :] <= idx[:, None]).repeat(h // hk, 1)
        local_keys = torch.cat((rk, kb), 3).float()
        scores = (g @ local_keys.transpose(-1, -2)) / math.sqrt(d)
        scores = scores.masked_fill(
            ~F.pad(valid, (0, 32), value=True)[:, :, None, None, :], -torch.inf
        )
        scores = scores.masked_fill(~F.pad(visible, (48, 0), value=True), -torch.inf)
        out = F.softmax(scores, -1) @ torch.cat((rv, vb), 3).float()
        if background is not None and not selection.no_linear:
            raw = block.phi(g) @ background
            mass = raw[..., -1:].clamp_min(1e-12)
            scale = 0.5 + 3 * torch.tanh(
                (qb.float() * gamma[None, None, :, None, :]).sum(-1, keepdim=True) / math.sqrt(d)
            )
            if adjusted:
                count = valid.sum(-1, keepdim=True) + idx + 1
                scale = (
                    scale
                    + (count / bg.clamp_min(1)[..., None]).clamp_max(1).log()[:, :, None, :, None]
                )
            log_bg = (mass.log() + block.gq(scale, hk)).masked_fill(
                (bg <= 0)[:, :, None, None, None], -torch.inf
            )
            log_ex = torch.logsumexp(scores, -1, keepdim=True)
            normalizer = torch.logaddexp(log_ex, log_bg)
            coeff = (log_bg - normalizer).exp()
            out = (log_ex - normalizer).exp() * out + coeff * (raw[..., :-1] / mass)
            grouped = coeff.detach().reshape(b, -1, h, 32, 1)
            fraction = flatten(grouped, n, r).mean()
    carry = LayerCache(keys, values, state, prior, partial_k, partial_v)
    return flatten(out.reshape_as(qb), n, r).to(q.dtype), carry, fraction

"""Propose bigrams starting at a prefix-only anchor, under the same posting budget."""

import torch
from torch.nn import functional as F

from adaptive_postings import training as base
from adaptive_postings.unigram import lookup as prior
from architecture import lexical
from confirmation_training.binding import bind
from one_index import lookup as first
from relay_alignment.cue import _unique

VERSION = "continuation-ordered-46-16-v1"


def picks(query, anchor, novel):
    """Use the original descending rank for everything outside the continuation."""
    step = torch.arange(12, device=query.device)
    endings = F.pad(anchor[..., :12], (8, 0), value=-1).unfold(-1, 12, 1)
    _, i, ok = _unique(endings == query[..., None, -12:], 11 - step)
    slots = torch.arange(15, device=query.device)
    following = ok[..., None] & (slots >= i[..., None] + 4)
    priority = torch.where(following, 30 - slots, slots)
    _, ids = torch.where(novel, priority, -1).topk(8, dim=-1)
    return torch.where(novel.gather(-1, ids), ids, -1)


def gate(query, pair, direct):
    anchor = pair[..., 0, :]
    pairs = first._pairs(anchor)
    novel = ~(pairs[..., None] == first._pairs(query).unsqueeze(-2)).any(-1)
    qgram = first._triples(query)
    match = (first._triples(pair).unsqueeze(-1) == qgram[..., None, None, :]).any(-2)
    both = (match & first._distinct(qgram).unsqueeze(-2)).sum(-1)
    f, s = both.unbind(-1)
    agram = first._triples(anchor)
    eligible = first._distinct(agram) & novel[..., :-1] & novel[..., 1:]
    attempt = (direct[..., 1] >= 0) & (f >= 2) & (f > s) & (eligible.sum(-1) >= 2)
    indices = picks(query, anchor, novel)
    code = lexical._buckets(anchor)[..., 16:].gather(-1, indices.clamp_min(0))
    return attempt, code, indices, f, s, agram, eligible


rerank = bind(prior.rerank, _gate=gate)
decide = torch.no_grad()(bind(base.decide.__wrapped__, rerank=rerank))
lookup = torch.no_grad()(bind(first.lookup.__wrapped__, rerank=rerank))

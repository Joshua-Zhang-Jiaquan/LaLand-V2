"""One 46-slot direct read followed by a single, mixed 16-slot read."""

import torch
from torch.nn import functional as F

from architecture import lexical
from confirmation_training.binding import bind
from one_index import lookup as base

MAX = lexical.MAX_PAGES
WIDTH = lexical.PAGE


def _weights(query):
    # Native duplicate rules apply across the entire query, even though only
    # seven of its fifteen bigrams are used to generate the initial proposals.
    own = query.unsqueeze(-1) == query.unsqueeze(-2)
    units = own.triu(1).any(-1)
    pairs = (own[..., :-1, :-1] & own[..., 1:, 1:]).triu(1).any(-1)
    w = torch.arange(WIDTH, 2 * WIDTH, dtype=torch.int32, device=query.device)
    return torch.where(units, 0, w), torch.where(pairs, 0, 2 * w[1:])


def _priorities(query, weights, pages, rows):
    # Score each slot once. Repeated nominations of a page have identical
    # priority, including the recency tie break, so they can be merged later.
    wu, wp = weights
    equal = rows[..., None] == query[..., None, None, :]
    unit = equal.any(-2)
    pair = (equal[..., :-1, :-1] & equal[..., 1:, 1:]).any(-2)
    score = (unit * wu.unsqueeze(-2)).sum(-1, dtype=torch.int32)
    score += (pair * wp.unsqueeze(-2)).sum(-1, dtype=torch.int32)
    return (score * MAX + pages).masked_fill((pages < 0) | (score == 0), -1)


def _rank(priority, pos):
    # Apply fallback only after merging scored candidates. A stage-A recency
    # placeholder might be displaced even by the last omitted query bigram.
    scores = priority.sort(-1, descending=True).values
    duplicate = F.pad(scores[..., 1:] == scores[..., :-1], (1, 0))
    scores = scores.masked_fill(duplicate, -1).sort(-1, descending=True).values
    ranked = (scores & (MAX - 1)).masked_fill(scores < 0, -1).long()
    newest = (pos - 2).clamp_min(-1)
    first = torch.where(ranked[..., 0] < 0, newest, ranked[..., 0])
    other = torch.where(first == newest, (newest - 1).clamp_min(-1), newest)
    second = torch.where(ranked[..., 1] < 0, other, ranked[..., 1])
    return torch.cat((first[..., None], second[..., None], ranked[..., 2:]), -1)


def _gate(query, pair, direct):
    anchor = pair[..., 0, :]
    pairs = base._pairs(anchor)
    novel = ~(pairs[..., None] == base._pairs(query).unsqueeze(-2)).any(-1)
    qgram = base._triples(query)
    match = (base._triples(pair).unsqueeze(-1) == qgram[..., None, None, :]).any(-2)
    both = (match & base._distinct(qgram).unsqueeze(-2)).sum(-1)
    f, s = both.unbind(-1)
    agram = base._triples(anchor)
    eligible = base._distinct(agram) & novel[..., :-1] & novel[..., 1:]
    attempt = (direct[..., 1] >= 0) & (f >= 2) & (f > s) & (eligible.sum(-1) >= 2)
    slots = torch.arange(WIDTH - 1, device=query.device)
    picks = torch.where(novel, slots, -1).topk(8, dim=-1).values
    code = lexical._buckets(anchor)[..., WIDTH:].gather(-1, picks.clamp_min(0))
    return attempt, code, picks, f, s, agram, eligible


def rerank(history, ids, query, pos, diagnostics):
    codes = lexical._buckets(query)
    pairs = codes[..., WIDTH:]
    primary = torch.cat((codes[..., :WIDTH], pairs[..., 8:]), -1)
    raw = history.read(primary, pos, 2)
    weights = _weights(query)
    scores = _priorities(query, weights, raw, ids.fetch(raw.long()).int())
    direct = _rank(scores, pos)
    pair = ids.fetch(direct[..., :2]).long()
    attempt, code, picks, f, s, agram, eligible = _gate(query, pair, direct)

    # Never read both continuations. At segment boundaries even novel exact
    # pairs may hash to a bucket on the latest (ineligible) page.
    keys = torch.where(attempt[..., None], code, pairs[..., :8])
    extra = history.read(keys, pos, 2, recent=pairs)
    rows = ids.fetch(extra.long()).int()

    # Dense arithmetic on all 16 fetched rows keeps a single shape. Only the
    # appropriate branch contributes. The meter charges both sets of checks.
    supplement = _priorities(query, weights, extra, rows)
    restored = _rank(torch.cat((scores, supplement), -1), pos)
    matches = (base._triples(rows).unsqueeze(-1) == agram[..., None, None, :]).any(-2)
    r = (matches & eligible.unsqueeze(-2)).sum(-1)
    omit = (picks < 0).repeat_interleave(2, -1) | (extra < 0)
    omit |= (extra == direct[..., :1]) | (extra == direct[..., 1:2])
    best = (r * MAX + extra).masked_fill(omit, -1).amax(-1)
    strength = torch.minimum(best // MAX, f)
    redirect = attempt & (strength >= 2) & (strength > s)
    routed = base._finish(direct, best & (MAX - 1), redirect)
    if diagnostics is not None:
        diagnostics.update(
            first_pass=direct[..., :2],
            attempted=attempt,
            redirected=redirect,
            failed=attempt & ~redirect,
            bypassed=~attempt,
        )
        if "lexical" in diagnostics:
            meter = diagnostics["lexical"]
            reads = query.size(0) * query.size(1)
            meter.update(
                token_comparisons=reads * 62 * WIDTH**2,
                adjacent_pair_checks=reads * 62 * (WIDTH - 1) ** 2,
                query_duplicate_checks=reads * (WIDTH**2 + (WIDTH - 1) ** 2),
                ordered_segment_searches=reads * 31 if history.sorted is not None else 0,
            )
    return torch.where(attempt[..., None], routed, restored)


# Reuse the exact segment guards, writer, empty-prefix behavior and base meter.
# Bind only the inner function, then reinstate its no-grad decorator. The
# original selector and all process-wide module dictionaries remain unchanged.
lookup = torch.no_grad()(bind(base.lookup.__wrapped__, rerank=rerank))

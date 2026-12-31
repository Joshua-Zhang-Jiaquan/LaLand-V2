"""Restore missing unigram runners-up or perform a two-hop read in sixteen lanes."""

import torch

from architecture import lexical
from confirmation_training.binding import bind
from one_index import lookup as original

from ..lookup import MAX, WIDTH, _gate, _priorities, _rank, _weights


def _mixed(history, pos, units, first, pairs, attempt, residual):
    """Read one page per lane from a single mixed request, newest first.

    On bypass, lane i asks for the predecessor of its first unigram hit.
    On attempts, neighboring lanes ask for ranks zero and one of a pair.
    A segment contains strictly newer pages than the immutable prior table.
    """
    chain = attempt[..., None]
    keys = torch.where(chain, residual.repeat_interleave(2, -1), units)
    local = None
    if history.sorted is not None:
        # The bound is exclusive. If the unigram is absent, an empty [0,0)
        # interval avoids crossing a bucket edge. Repeated events on the
        # first-hit page are all excluded by the same page-ID bound.
        limit = torch.where(chain, (pos - 1)[None, :, None], first.clamp_min(0))
        bound = (keys * MAX + limit).flatten(1).contiguous()
        ranks = (torch.searchsorted(history.sorted, bound) - 1).view_as(keys)
        # A pair has identical lookup bounds for both lanes. On the odd lane
        # jump over the entire newest page's run of equal events.
        odd = ranks[..., 1::2]
        previous = history.begin.gather(1, odd.clamp_min(0).flatten(1)).view_as(odd) - 1
        ranks = torch.stack((ranks[..., ::2], torch.where(chain, previous, odd)), -1)
        local = history.previous(keys.flatten(1), ranks.flatten(1), 1).view_as(keys)

    if history.prior is not None:
        # At the first boundary the visible page is in the prior. Every
        # direct token occurs there, and a novel pair may collide with it.
        collision = (residual[:, 0, :, None] == pairs[:, 0, None, :]).any(-1)
        # A prior first hit already used the newest eligible unigram slot.
        # A first hit from this segment leaves prior slot zero available.
        unit_slot = (first < pos[0]).long()
        unit_slot[:, 0] += 1
        # For an anchor pair with a local newest page, the first prior hit
        # is enough to fill a missing runner-up. Otherwise use both ranks.
        ordinal = torch.arange(WIDTH, device=keys.device) % 2
        pair_slot = ordinal.expand_as(keys).clone()
        if local is not None:
            pair_slot[..., 1::2] *= local[..., ::2] < 0
        pair_slot[:, 0] += collision.repeat_interleave(2, -1)
        address = 3 * keys + torch.where(chain, pair_slot, unit_slot)
        older = history.prior.flatten(1).gather(1, address.flatten(1)).view_as(keys)
        local = older if local is None else torch.maximum(local, older)
    return local.masked_fill(~chain & (first < 0), -1)


def rerank(history, ids, query, pos, diagnostics):
    codes = lexical._buckets(query)
    units, pairs = codes[..., :WIDTH], codes[..., WIDTH:]
    first = history.read(units, pos, 1)
    raw = torch.cat((first, history.read(pairs, pos, 2)), -1)
    weights = _weights(query)
    scores = _priorities(query, weights, raw, ids.fetch(raw.long()).int())
    direct = _rank(scores, pos)
    provisional = ids.fetch(direct[..., :2]).long()
    attempt, code, picks, f, s, agram, eligible = _gate(query, provisional, direct)

    extra = _mixed(history, pos, units, first, pairs, attempt, code)
    rows = ids.fetch(extra.long()).int()
    # Both score grids run on the same sixteen raw pages. The bypass merges
    # the real lexical scores before applying fallback and duplicate removal.
    supplement = _priorities(query, weights, extra, rows)
    restored = _rank(torch.cat((scores, supplement), -1), pos)
    matches = (original._triples(rows).unsqueeze(-1) == agram[..., None, None, :]).any(-2)
    r = (matches & eligible.unsqueeze(-2)).sum(-1)
    omit = (picks < 0).repeat_interleave(2, -1) | (extra < 0)
    omit |= (extra == direct[..., :1]) | (extra == direct[..., 1:2])
    best = (r * MAX + extra).masked_fill(omit, -1).amax(-1)
    strength = torch.minimum(best // MAX, f)
    redirect = attempt & (strength >= 2) & (strength > s)
    routed = original._finish(direct, best & (MAX - 1), redirect)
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
            ordered = reads if history.sorted is not None else 0
            meter.update(
                token_comparisons=reads * 62 * WIDTH**2,
                adjacent_pair_checks=reads * 62 * (WIDTH - 1) ** 2,
                query_duplicate_checks=reads * (WIDTH**2 + (WIDTH - 1) ** 2),
                ordered_segment_searches=ordered * (16 + 15 + 16),
                sorted_query_words=ordered * 62,
                query_ordinal_gathers=ordered * (15 + 8),
                sorted_writer_words=2 * meter["sorted_events"],
                writer_ordinal_gathers=meter["sorted_events"],
            )
    return torch.where(attempt[..., None], routed, restored)


# Share input guards, no-op and write-only paths, base costs and immutable writer.
lookup = torch.no_grad()(bind(original.lookup.__wrapped__, rerank=rerank))

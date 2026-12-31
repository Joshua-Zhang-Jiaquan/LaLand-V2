"""One immutable lexical index, one final pair and no target information.

Direct phase takes one posting per query token and two per adjacent pair.
The second phase probes eight pairs present in a tentative anchor and absent
from the latest page. Only complete unmasked pages are indexed.
"""

import torch
from torch.nn import functional as F

from architecture import lexical

MAX = lexical.MAX_PAGES
WIDTH = lexical.PAGE
BUCKETS = lexical.BUCKETS
PROBES = 46 + 16


def _jump(values):
    """First rank of each equal run in a batched 2D sorted array."""
    first = F.pad(values[:, 1:] != values[:, :-1], (1, 0), value=True)
    return (
        torch.where(first, torch.arange(values.size(-1), device=values.device), 0)
        .cummax(1)
        .values
    )


class History:
    """One ordered segment, shared by all queries and the outgoing index write.

    A search must use an absolute exclusive bound in the ordered segment,
    including at the very first query. The earlier index is immutable.
    """

    def __init__(self, new, offset, prior):
        self.prior = prior
        self.sorted = None
        if new is not None:
            pages = torch.arange(offset, offset + new.size(1), device=new.device)
            events = lexical._buckets(new) * MAX + pages[None, :, None]
            self.sorted = events.flatten(1).sort(-1).values
            self.begin = _jump(self.sorted)

    def previous(self, code, rank, count):
        """Latest distinct page or two per bucket from the new segment."""
        if count == 2:
            previous = self.begin.gather(1, rank.clamp_min(0)) - 1
            rank = torch.stack((rank, previous), -1)
        else:
            rank = rank[..., None]
        events = self.sorted.gather(1, rank.clamp_min(0).flatten(1)).reshape_as(rank)
        good = (rank >= 0) & ((events >> 15) == code[..., None])
        return torch.where(good, events & (MAX - 1), -1).int()

    def read(self, codes, pos, count, recent=None):
        """Most recent distinct historical postings, excluding the visible page."""
        batch, blocks, width = codes.shape
        code = codes.flatten(1)
        bound = pos[None, :, None] - 1
        hits = None
        if self.sorted is not None:
            limits = (codes * MAX + bound).flatten(1).contiguous()
            rank = torch.searchsorted(self.sorted, limits) - 1
            hits = self.previous(code, rank, count)
        if self.prior is not None:
            # At the first boundary rank zero is the visible page exactly
            # when this bucket occurs there. Direct keys always occur. Novel
            # residual bigrams can still collide, so compare their bucket IDs.
            shift = torch.zeros_like(codes)
            if recent is None:
                shift[:, 0, :] = 1
            else:
                shift[:, 0, :] = (codes[:, 0, :, None] == recent[:, 0, None, :]).any(-1)
            slots = (3 * codes + shift).flatten(1)[..., None] + torch.arange(
                count, device=code.device
            )
            rows = self.prior.flatten(1).gather(1, slots.flatten(1)).view_as(slots)
            if hits is not None:
                rows = torch.cat((rows, hits), dim=-1)
            hits = rows.topk(count, -1).values
        return hits.reshape(batch, blocks, width * count)

    def write(self):
        if self.sorted is None:
            return self.prior
        events = self.sorted
        code = events >> 15
        hits = self.previous(code, self.begin - 1, 2)
        if self.prior is None:
            carry = torch.full(
                (events.size(0), *lexical.INDEX_SHAPE),
                -1,
                device=events.device,
                dtype=torch.int32,
            )
        else:
            carry = self.prior.clone()
            old = self.prior.gather(1, code[..., None].expand(-1, -1, 2))
            hits = torch.cat((hits, old), -1).topk(2, -1).values
        writes = torch.cat(((events & (MAX - 1)).int()[..., None], hits), -1)
        carry.scatter_reduce_(
            1, code[..., None].expand_as(writes), writes, reduce="amax"
        )
        return carry


def _pairs(ids):
    return (ids[..., :-1].long() << 18) + ids[..., 1:]


def _triples(ids):
    return (_pairs(ids)[..., :-1] << 18) + ids[..., 2:]


def _distinct(items):
    return ~(items.unsqueeze(-1) == items.unsqueeze(-2)).triu(1).any(-1)


def _finish(direct, secondary, changed):
    # Keep the actual first pair, then the exact-ranked direct candidates.
    # A raw posting alone never earns a shortlist or region hit.
    chosen = torch.where(changed, secondary, direct[..., 1])
    tail = direct[..., 1:]
    positions = torch.arange(tail.size(-1), device=direct.device)
    src = positions + (tail == chosen[..., None]).long().cumsum(-1).clamp_max(1)
    rest = F.pad(tail, (0, 1), value=-1).gather(-1, src)
    order = torch.cat((direct[..., :1], chosen[..., None], rest), -1)
    return F.pad(order, (0, PROBES - order.size(-1)), value=-1)


def rerank(history, ids, query, pos, diagnostics):
    codes = lexical._buckets(query)
    postings = torch.cat(
        (
            history.read(codes[..., :WIDTH], pos, 1),
            history.read(codes[..., WIDTH:], pos, 2),
        ),
        -1,
    )
    direct = lexical._rerank(query, postings, ids, pos)
    # Gather the provisional pair's raw IDs. No K/V read or partition has
    # happened yet. This second ID access is charged explicitly in the meter.
    pair = ids.fetch(direct[..., :2]).long()
    anchor = pair[..., 0, :]
    pairs = _pairs(anchor)
    novel = ~(pairs[..., None] == _pairs(query).unsqueeze(-2)).any(-1)
    slots = torch.arange(WIDTH - 1, device=query.device)
    picks = torch.where(novel, slots, -1).topk(8, dim=-1).values
    code = lexical._buckets(anchor)[..., WIDTH:].gather(-1, picks.clamp_min(0))
    other = history.read(code, pos, 2, recent=codes[..., WIDTH:]).long()
    other = other.masked_fill((picks < 0).repeat_interleave(2, -1), -1)
    other = other.masked_fill(
        (other == direct[..., :1]) | (other == direct[..., 1:2]), -1
    )
    # Count *distinct* exact grams. Packed 18-bit symbols fit signed int64.
    qgram = _triples(query)
    pairs_match = (_triples(pair).unsqueeze(-1) == qgram[..., None, None, :]).any(-2)
    both = (pairs_match & _distinct(qgram).unsqueeze(-2)).sum(-1)
    agram = _triples(anchor)
    allowed = _distinct(agram) & novel[..., 1:] & novel[..., :-1]
    residual = _triples(ids.fetch(other).long())
    matches = (residual.unsqueeze(-1) == agram[..., None, None, :]).any(-2)
    score = (matches & allowed.unsqueeze(-2)).sum(-1)
    priority = (score * MAX + other).masked_fill(other < 0, -1).amax(-1)
    strength = torch.minimum(priority // MAX, both[..., 0])
    redirect = (direct[..., 1] >= 0) & (strength >= 2) & (strength > both[..., 1])
    if diagnostics is not None:
        diagnostics["first_pass"] = direct[..., :2]
        diagnostics["redirected"] = redirect
    return _finish(direct, priority & (MAX - 1), redirect)


@torch.no_grad()
def lookup(
    new,
    pos,
    offset,
    prior,
    ids,
    batch,
    *,
    skip=False,
    diagnostics=None,
    text_vocab=BUCKETS,
):
    if skip:
        return lexical.lookup(
            new,
            pos,
            offset,
            prior,
            ids,
            batch,
            skip=True,
            diagnostics=diagnostics,
            text_vocab=text_vocab,
        )
    if (
        type(offset) is not int
        or offset < 0
        or offset % 2
        or type(batch) is not int
        or batch <= 0
        or pos.ndim != 1
        or pos.dtype != torch.long
    ):
        raise ValueError("unaligned query positions")
    s = len(pos)
    n = 0 if new is None else 2 * s
    if (
        s < 1
        or (new is None and s != 1)
        or offset + 2 * s > MAX
        or not 0 < text_vocab <= BUCKETS
    ):
        raise ValueError("invalid prefix extent")
    lexical._require(
        (pos == offset + torch.arange(0, 2 * s, 2, device=pos.device)).all(),
        "noncausal query order",
    )
    if (prior is not None) != (offset != 0) or (
        prior is not None
        and (
            prior.shape != (batch, *lexical.INDEX_SHAPE)
            or prior.dtype != torch.int32
            or prior.device != pos.device
        )
    ):
        raise ValueError("wrong prior")
    if offset + n and (
        ids is None
        or ids.start
        or ids.size(1) != offset + n
        or any(
            t.ndim != 3
            or t.size(0) != batch
            or t.size(-1) != WIDTH
            or t.device != pos.device
            or t.dtype != torch.int32
            for t in ids.chunks
        )
    ):
        raise ValueError("expected on-device ID archive")
    if new is not None:
        if (
            new.shape != (batch, n, WIDTH)
            or new.dtype != torch.int32
            or new.device != pos.device
        ):
            raise ValueError("expected complete int32 pages")
        lexical._require(((new >= 0) & (new < text_vocab)).all(), "invalid token")
    if diagnostics is not None:
        meter = lexical.work(batch, offset, n, s, 0 if ids is None else len(ids.chunks))
        if ids is not None:
            meter["archive_gather_bytes"] += batch * s * 2 * WIDTH * 4 * len(ids.chunks)
        meter["additional_id_slots"] = batch * s * 2 if ids is not None else 0
        meter["ordered_segment_searches"] = (
            batch * s * (WIDTH + WIDTH - 1 + 8) if n else 0
        )
        meter["prior_probe_words"] = batch * s * PROBES if offset else 0
        meter["prior_posting_reads"] = (
            2 * meter["sorted_events"] * (offset > 0) + meter["prior_probe_words"]
        )
        # The second rerank compares exact trigrams separately.
        reads = batch * s if ids is not None else 0
        meter["token_comparisons"] = reads * 46 * WIDTH**2
        meter["adjacent_pair_checks"] = reads * 46 * (WIDTH - 1) ** 2
        meter["trigram_comparisons"] = reads * 18 * (WIDTH - 2) ** 2
        meter["novel_pair_comparisons"] = reads * (WIDTH - 1) ** 2
        meter["distinct_trigram_comparisons"] = reads * 2 * (WIDTH - 2) ** 2
        meter["collision_checks_at_boundary"] = batch * 8 * (WIDTH - 1) if offset else 0
        diagnostics["lexical"] = meter
    if offset + n == 0:
        return pos.new_full((batch, s, PROBES), -1), None
    history = History(new, offset, prior)
    query = ids.fetch((pos - 1)[None, :, None].expand(batch, -1, -1)).squeeze(2).int()
    return rerank(history, ids, query, pos, diagnostics), history.write()

"""Keep native remote reads only with a contiguous suffix match and room to continue."""

import torch

from architecture import lexical

from . import VERSION


_GROUP = 256 // lexical.PAGE
_HISTORY = 240
_SUFFIX = 4


def cutoff(pos):
    """Earliest local page at each absolute block start, expressed in pages.

    With t = 16 * pos this is max(0, 16 * (t // 256) - 240).
    The first nonzero cutoff is at t = 4096, even on a segment boundary.
    """
    return ((pos // _GROUP) * _GROUP - _HISTORY).clamp_min(0)


class _Reads:
    """Per-call tap on the two existing archive reads of native lexical.lookup.

    The verified query and deduplicated candidate rows are retained briefly
    for the gate. No additional archive fetch, scan or index write is needed.
    """

    def __init__(self, ids):
        self.archive = ids
        self.start, self.chunks, self.size = ids.start, ids.chunks, ids.size

    def fetch(self, addresses):
        rows = self.archive.fetch(addresses)
        if addresses.size(-1) == 1:
            self.query = rows.squeeze(2)
        elif addresses.size(-1) == lexical.CANDIDATES:
            self.addresses, self.candidates = addresses, rows
        else:
            raise RuntimeError("unexpected lexical archive read width")
        return rows


def _restricted(native, pos, floor):
    """Produce the exact local ranking, including padding and native fallbacks.

    Removing a chronological prefix cannot expose an additional recent
    posting from a bucket. Scores depend only on the candidate and query.
    Stable filtering therefore gives the local ranking before fallback.
    A fallback already in the native list is always local for positive
    cutoffs. If its remote partner is removed it becomes the local first
    fallback, as it would on a fresh lookup over the truncated archive.
    """
    keep = native >= floor[..., None]
    # Unique destinations. Pack survivors in score order at the left and
    # fill from the right with -1. No sort, tie-breaking or repeated writes.
    count = keep.long().cumsum(-1)
    width = native.size(-1)
    index = torch.arange(width, device=native.device)
    dst = torch.where(keep, count - 1, width - 1 - index + count)
    ranked = torch.empty_like(native).scatter_(-1, dst, native.masked_fill(~keep, -1))
    newest = pos - 2
    first = torch.where(ranked[..., 0] < 0, newest, ranked[..., 0])
    alternate = torch.where(first == newest, newest - 1, newest)
    second = torch.where(ranked[..., 1] < 0, alternate, ranked[..., 1])
    return torch.cat((first[..., None], second[..., None], ranked[..., 2:]), -1)


def _gate(reads, native, pos, start):
    """Inspect only the native pair on positive-cutoff lanes.

    The former query page is automatic recency, excluded from the postings.
    Offsets 0..11 in a historical page allow at least one following token.
    Its value is never inspected as part of the decision.
    """
    floor = cutoff(pos)
    local = _restricted(native, pos, floor)
    pair = native[..., :2]
    remote = (pair >= 0) & (pair < floor[..., None])
    # Every remote address came from a posting. A fallback may have no row,
    # but is local and cannot qualify. Take two rows from the cached gather.
    found, slots = (pair[..., None] == reads.addresses[:, start:, None, :]).max(-1)
    pages = reads.candidates[:, start:].gather(2, slots[..., None].expand(-1, -1, -1, lexical.PAGE))
    suffix = reads.query[:, start:, None, None, -_SUFFIX:]
    windows = pages[..., :-1].unfold(-1, _SUFFIX, 1)
    exact = (windows == suffix).all(-1).any(-1)
    match = (remote & found & exact).any(-1)
    redirect = remote.any(-1) & ~match
    return torch.where(redirect[..., None], local, native), local[..., :2], match, redirect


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
    text_vocab=lexical.BUCKETS,
):
    """Native index and scoring, plus a prefix-only choice of the historical pair.

    During parallel training the archive includes clean future pages. Only
    the native causal reads pass through the tap. A commit-only call stays
    on the original writer. Carry and incoming chunks are never modified.
    """
    reads = _Reads(ids) if ids is not None and not skip else ids
    native, carry = lexical.lookup(
        new,
        pos,
        offset,
        prior,
        reads,
        batch,
        skip=skip,
        diagnostics=diagnostics,
        text_vocab=text_vocab,
    )
    # Native validation establishes pos[i] = offset + 2*i. Avoid GPU sync.
    start = min(pos.numel(), max(0, (_HISTORY + _GROUP - offset) // 2))
    queries = 0 if skip else batch * (pos.numel() - start)
    if diagnostics is not None:
        diagnostics["lexical"].update(
            gate_queries=queries,
            gate_rank_slots=queries * lexical.CANDIDATES,
            gate_address_checks=queries * 2 * lexical.CANDIDATES,
            gate_cached_id_slots=queries * 2,
            gate_token_comparisons=queries * 2 * (lexical.PAGE - _SUFFIX) * _SUFFIX,
        )
    if skip:
        return native, carry
    if queries:
        tail, local, match, redirect = _gate(reads, native[:, start:], pos[start:], start)
        result = torch.cat((native[:, :start], tail), 1) if start else tail
    else:
        result = native
    if diagnostics is not None:
        prefix = native[:, :start, :2]
        empty = native.new_zeros((batch, start), dtype=torch.bool)
        diagnostics.update(
            native_pair=native[..., :2],
            local_pair=torch.cat((prefix, local), 1) if queries else prefix,
            remote_match=torch.cat((empty, match), 1) if queries else empty,
            redirected=torch.cat((empty, redirect), 1) if queries else empty,
        )
    return result, carry

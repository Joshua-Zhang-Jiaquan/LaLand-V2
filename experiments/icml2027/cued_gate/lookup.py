"""Allow a short terminal cue or a longer contiguous cue on a native distant page."""

from typing import NamedTuple

import torch

from architecture import lexical
from contiguous_gate.lookup import _GROUP, _HISTORY, _Reads, _restricted, cutoff


class Selection(NamedTuple):
    ranking: torch.Tensor
    local_pair: torch.Tensor
    suffix_match: torch.Tensor
    long_match: torch.Tensor
    redirected: torch.Tensor


def _matches(query, pages):
    """Exact matches on two cached pages, always leaving a following token.

    match[..., i, j] compares historical position i with query position j.
    Doubling along the diagonal builds contiguous lengths two, four and
    eight. Omitting the final historical position gives 12 x 13 length-four
    windows and 8 x 9 length-eight windows. The short rule uses only the
    final query column. There are no cross-page or cross-slot matches.
    """
    match = pages[..., :-1, None] == query[..., None, None, :]
    pair = match[..., :-1, :-1] & match[..., 1:, 1:]
    four = pair[..., :-2, :-2] & pair[..., 2:, 2:]
    eight = four[..., :-4, :-4] & four[..., 4:, 4:]
    return four[..., -1].any(-1), eight.any(-1).any(-1)


def _gate(reads, native, pos, start):
    """Choose the whole native or whole restricted order, using prefix IDs only."""
    floor = cutoff(pos)
    local = _restricted(native, pos, floor)
    pair = native[..., :2]
    far = (pair >= 0) & (pair < floor[..., None])
    found, slots = (pair[..., None] == reads.addresses[:, start:, None, :]).max(-1)
    pages = reads.candidates[:, start:].gather(2, slots[..., None].expand(-1, -1, -1, lexical.PAGE))
    short, long = _matches(reads.query[:, start:], pages)
    suffix = (far & found & short).any(-1)
    extended = (far & found & long).any(-1)
    redirect = far.any(-1) & ~(suffix | extended)
    order = torch.where(redirect[..., None], local, native)
    return Selection(order, local[..., :2], suffix, extended, redirect)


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
    """Native validated writer and ranking with a bounded second decision.

    The cached candidate rows come from the same 62 posting slots. Every
    lane at a positive cutoff runs both tests on both slots, including
    fallbacks and local pages. Only distant native addresses can qualify.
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
    start = min(pos.numel(), max(0, (_HISTORY + _GROUP - offset) // 2))
    queries = 0 if skip else batch * (pos.numel() - start)
    if diagnostics is not None:
        diagnostics["lexical"].update(
            gate_queries=queries,
            gate_rank_slots=queries * lexical.CANDIDATES,
            gate_address_checks=queries * 2 * lexical.CANDIDATES,
            gate_cached_id_slots=queries * 2,
            gate_token_comparisons=queries * 2 * 15 * 16,
            gate_pair_checks=queries * 2 * 14 * 15,
            gate_four_checks=queries * 2 * 12 * 13,
            gate_eight_checks=queries * 2 * 8 * 9,
        )
    if skip:
        return native, carry
    if queries:
        selected = _gate(reads, native[:, start:], pos[start:], start)
        tail = selected.ranking
        result = torch.cat((native[:, :start], tail), 1) if start else tail
    else:
        result = native
    if diagnostics is not None:
        prefix = native[:, :start, :2]
        empty = native.new_zeros((batch, start), dtype=torch.bool)
        suffix = torch.cat((empty, selected.suffix_match), 1) if queries else empty
        extended = torch.cat((empty, selected.long_match), 1) if queries else empty
        diagnostics.update(
            native_pair=native[..., :2],
            local_pair=torch.cat((prefix, selected.local_pair), 1) if queries else prefix,
            suffix_match=suffix,
            long_match=extended,
            remote_match=suffix | extended,
            redirected=torch.cat((empty, selected.redirected), 1) if queries else empty,
        )
    return result, carry

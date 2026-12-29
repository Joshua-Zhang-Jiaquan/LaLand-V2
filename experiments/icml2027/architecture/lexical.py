"""Fixed-budget lexical prefix lookup with exact reranking of hashed postings.

Each complete page emits one event per unigram and adjacent token pair. Sorting
within a segment lets every event see its two newest *distinct* predecessor
pages, without inspecting future matches or walking a posting list. All state
transitions are functional, including the writes performed on checkpoint replay.
"""

import torch
from torch.nn import functional as F


PAGE = 16
MAX_PAGES = 1 << 15
BUCKETS = 1 << 18
EVENTS = 2 * PAGE - 1
CANDIDATES = 2 * EVENTS
INDEX_SHAPE = (2 * BUCKETS, 3)


def work(batch, offset, new_pages, queries, chunks):
    """Counts for one invocation, excluding replay and common K/V and pointer work.

    Query and page counts supplied here are per row. Padded lanes count as
    executed work. Archive reads include all physical chunks in Pages.fetch.
    """
    writes = batch * new_pages * EVENTS
    reads = batch * queries if chunks else 0
    index = batch * 2 * BUCKETS * 3 * 4
    return {
        "sorted_events": writes,
        "prior_posting_reads": (2 * writes + (CANDIDATES * batch if reads else 0)) if offset else 0,
        "index_snapshot_bytes": index if writes else 0,
        "posting_write_offers": 3 * writes,
        "posting_probes": CANDIDATES * reads,
        "token_comparisons": PAGE**2 * CANDIDATES * reads,
        "adjacent_pair_checks": (PAGE - 1) ** 2 * CANDIDATES * reads,
        "archive_gather_bytes": (1 + CANDIDATES) * reads * chunks * PAGE * 4,
        "index_bytes": index if offset + new_pages else 0,
        "raw_id_bytes": batch * (offset + new_pages) * PAGE * 4,
    }


def _buckets(ids):
    raw = ids.long()
    # Unit keys occupy a separate half of the table from pair hashes. Use
    # int64 even for int32 archives to avoid overflow at Qwen vocabulary size.
    pairs = ((raw[..., :-1] * 1000003) ^ (raw[..., 1:] * 104729)) & (BUCKETS - 1)
    return torch.cat((raw, pairs + BUCKETS), -1)


def _append(new, offset, prior, query):
    """One bounded sort per row. Return prior matches for internal block cuts."""
    b, n, _ = new.shape
    dev = new.device
    page = offset + torch.arange(n, device=dev)
    packed = _buckets(new) * MAX_PAGES + page[None, :, None]
    ordered, perm = packed.flatten(1).sort(-1)
    code = ordered >> 15
    current = ordered & (MAX_PAGES - 1)

    # Consecutive equal events come from a repeated key in one page. Jump
    # across the full run before taking each predecessor, including collisions.
    first = F.pad(ordered[:, 1:] != ordered[:, :-1], (1, 0), value=True)
    index = torch.arange(ordered.size(1), device=dev)
    begin = torch.where(first, index, 0).cummax(1).values
    prev = begin - 1
    older = begin.gather(1, prev.clamp_min(0)) - 1
    idx = torch.stack((prev, older), -1)
    neighbor = ordered.gather(1, idx.clamp_min(0).flatten(1)).reshape_as(idx)
    present = (idx >= 0) & ((neighbor >> 15) == code[..., None])
    hits = torch.where(present, neighbor & (MAX_PAGES - 1), -1).to(torch.int32)
    if prior is None:
        carry = torch.full((b, *INDEX_SHAPE), -1, device=dev, dtype=torch.int32)
    else:
        old = prior.gather(1, code[..., None].expand(-1, -1, 2))
        hits = torch.cat((hits, old), -1).topk(2, -1).values
        carry = prior.clone()

    # Each of the three ranks increases monotonically as page IDs advance.
    # Integer max combines duplicate writers, independently for each rank.
    offer = torch.cat((current.to(torch.int32)[..., None], hits), -1)
    carry.scatter_reduce_(1, code[..., None].expand_as(offer), offer, reduce="amax")
    if not query or n == 2:
        return None, carry
    chronological = torch.empty_like(hits).scatter_(1, perm[..., None].expand_as(hits), hits)
    # The odd page immediately preceding a boundary is read automatically.
    # Its predecessor lists are precisely the eligible historical candidates.
    internal = chronological.view(b, n, CANDIDATES)[:, 1:-1:2]
    return internal, carry


def _rerank(query, postings, ids, pos):
    # The score for a distinct query feature uses only its last occurrence.
    # Exact neighboring diagonal token matches validate the pair hash.
    raw = postings.sort(-1, descending=True).values
    repeated = F.pad(raw[..., 1:] == raw[..., :-1], (1, 0))
    raw = raw.masked_fill(repeated, -1)
    candidates = ids.fetch(raw.long()).to(torch.int32)
    equal = candidates[..., None] == query[..., None, None, :]
    unigram = equal.any(-2)
    pair = (equal[..., :-1, :-1] & equal[..., 1:, 1:]).any(-2)
    own = query.unsqueeze(-1) == query.unsqueeze(-2)
    repeat_u = own.triu(1).any(-1)
    repeat_p = (own[..., :-1, :-1] & own[..., 1:, 1:]).triu(1).any(-1)
    w = torch.arange(PAGE, 2 * PAGE, device=raw.device, dtype=torch.int32)
    wu = torch.where(repeat_u, 0, w)
    wp = torch.where(repeat_p, 0, 2 * w[1:])
    scores = (unigram * wu.unsqueeze(-2)).sum(-1, dtype=torch.int32)
    scores = scores + (pair * wp.unsqueeze(-2)).sum(-1, dtype=torch.int32)
    # Break ties by recency. 31 * (16 + 2*15) * 32768 fits signed int32.
    priority = (scores * MAX_PAGES + raw).masked_fill((raw < 0) | (scores == 0), -1)
    ranked = priority.sort(-1, descending=True).values
    ranked = (ranked & (MAX_PAGES - 1)).masked_fill(ranked < 0, -1).long()
    fallback = (pos - 2).clamp_min(-1)
    first = torch.where(ranked[..., 0] < 0, fallback, ranked[..., 0])
    alternate = torch.where(first == fallback, (fallback - 1).clamp_min(-1), fallback)
    second = torch.where(ranked[..., 1] < 0, alternate, ranked[..., 1])
    return torch.cat((first[..., None], second[..., None], ranked[..., 2:]), -1)


def _require(condition, message):
    if condition.is_cuda:
        torch._assert_async(condition, message)
    elif not condition:
        raise ValueError(message)


@torch.no_grad()
def lookup(
    new, pos, offset, prior, ids, batch, *, skip=False, diagnostics=None, text_vocab=BUCKETS
):
    """Rank all prefix queries and/or insert clean new pages into an immutable state.

    `new=None` issues a single read-only query. Otherwise `new` is [B,2*S,16]
    int32 data, `ids` includes these new pages, and positions are block starts
    expressed in pages. No model activations or labels enter this interface.
    """
    if offset < 0 or offset % 2 or pos.ndim != 1 or pos.dtype != torch.long:
        raise ValueError("lexical queries require aligned absolute block positions")
    b, s = batch, pos.numel()
    n = 0 if new is None else 2 * s
    if s < 1 or offset + 2 * s > MAX_PAGES or (new is None and (s != 1 or skip)):
        raise ValueError("lexical prefix exceeds capacity or has an invalid query count")
    if not 0 < text_vocab <= BUCKETS:
        raise ValueError("lexical supports at most 18-bit text IDs")
    _require(
        (pos == offset + torch.arange(0, 2 * s, 2, device=pos.device)).all(),
        "lexical queries must be aligned to the segment start",
    )
    if offset:
        if (
            prior is None
            or prior.shape != (b, *INDEX_SHAPE)
            or prior.dtype != torch.int32
            or prior.device != pos.device
        ):
            raise ValueError("prefill the lexical index using the same model")
    elif prior is not None:
        raise ValueError("unexpected lexical index for an empty prefix")
    if offset + n and (
        ids is None
        or ids.start
        or ids.size(1) != offset + n
        or any(
            t.device != pos.device
            or t.dtype != torch.int32
            or t.ndim != 3
            or t.size(0) != b
            or t.size(2) != PAGE
            for t in ids.chunks
        )
    ):
        raise ValueError("lexical lookup requires a matching on-device ID archive")
    if diagnostics is not None:
        diagnostics["lexical"] = work(
            b, offset, n, 0 if skip else s, 0 if ids is None else len(ids.chunks)
        )
    if offset + n == 0:
        return pos.new_full((b, s, CANDIDATES), -1), None
    internal = None
    carry = prior
    if new is not None:
        if new.shape != (b, n, PAGE) or new.dtype != torch.int32 or new.device != pos.device:
            raise ValueError("lexical writes require complete int32 pages")
        _require(
            ((new >= 0) & (new < text_vocab)).all(), "lexical index requires clean 18-bit text IDs"
        )
        internal, carry = _append(new, offset, prior, not skip)
    if skip:
        return None, carry
    query = ids.fetch((pos - 1)[None, :, None].expand(b, -1, -1)).squeeze(2).to(torch.int32)
    if prior is None:
        first = query.new_full((b, 1, CANDIDATES), -1)
    else:
        # Prior already contains the most recent page itself at rank zero.
        previous = _buckets(query[:, 0])
        first = (
            prior[..., 1:]
            .gather(1, previous[..., None].expand(-1, -1, 2))
            .reshape(b, 1, CANDIDATES)
        )
    postings = first if internal is None else torch.cat((first, internal), 1)
    return _rerank(query, postings, ids, pos), carry

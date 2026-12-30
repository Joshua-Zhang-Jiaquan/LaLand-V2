"""Prefix-only ranking with the frozen page geometry. No targets or answers enter this module."""

from dataclasses import dataclass
from math import isfinite

from query_replay.binding import require


@dataclass(frozen=True)
class Search:
    collisions: frozenset
    posted: frozenset
    ranked: tuple
    exhaustive: tuple

    def native(self):
        """Recreate the padded diagnostics independently from page membership and rank."""
        candidates = (-1,) * (64 - len(self.ranked)) + tuple(sorted(self.ranked))
        short = (self.ranked + (-1,) * 16)[:16]
        regions = tuple(dict.fromkeys(i // 8 for i in short if i >= 0))
        return dict(
            candidates=candidates,
            shortlist=short,
            selected=short[:2],
            regions=(regions + (-1,) * 4)[:4],
        )


def rank(scores, codes, query):
    """The index of each score is the absolute legal page ID. Exclude recency upstream."""
    n = len(scores)
    require(
        1 <= n <= 1021
        and len(codes) == len(query) == 4
        and all(type(s) in (int, float) and isfinite(s) for s in scores)
        and all(len(row) == n for row in codes)
        and all(type(v) is int and 0 <= v < 4096 for row in (*codes, query) for v in row),
        "Invalid score or projection geometry",
    )
    collisions, posted = set(), set()
    for row, bucket in zip(codes, query, strict=True):
        matches = [i for i, code in enumerate(row) if code == bucket]
        collisions.update(matches)
        posted.update(matches[-16:])
    candidates = posted.copy()
    for page in (n - 1, n - 2):
        if page >= 0 and len(candidates) < 2:
            candidates.add(page)
    full = tuple(sorted(range(n), key=lambda i: (-scores[i], i)))
    bounded = tuple(i for i in full if i in candidates)
    return Search(frozenset(collisions), frozenset(posted), bounded, full)


def search(table, planes, visible, *, first):
    """Search completed pages up to and including the query, with native FP32 shapes."""
    import torch
    from torch.nn import functional as F
    from architecture import archive

    n = visible.numel()
    require(
        type(first) is bool
        and visible.ndim == 1
        and visible.dtype == torch.long
        and visible.device.type == table.device.type == planes.device.type == "cpu"
        and table.ndim == 2
        and planes.shape == (table.shape[1], 48)
        and table.dtype == planes.dtype == torch.float32
        and not torch.is_grad_enabled()
        and 32 <= n <= 16352 - 32 * int(first)
        and n % 32 == 0,
        "Expected an aligned CPU inference prefix",
    )
    # The first route is computed as the final block opens. Preserve the projection
    # batch shape, substituting two all-zero pages for that block before hashing.
    # The next route uses a one-query lookup on the completed prefix.
    total = n + 32 * int(first)
    pages, hashes = [], []
    for start in range(0, total, 4096):
        stop = min(total, start + 4096)
        tokens = table.index_select(0, visible[start:stop])
        require(torch.isfinite(tokens).all().item(), "Nonfinite embedding")
        if stop > n:
            tokens = torch.cat((tokens, tokens.new_zeros((stop - n, table.size(1)))))
        means = tokens.view(1, -1, 16, table.size(1)).mean(2)
        keys = F.normalize(means, dim=-1, eps=1e-6)
        pages.append(keys)
        hashes.append(archive.hashes(keys, planes))

    p = n // 16
    keys = torch.cat(pages, dim=1)[:, :p]
    codes = torch.cat(hashes, dim=2)[0, :, : p - 1]
    q = keys[:, p - 1 : p]
    if first:
        chunk_start = ((total - 1) // 4096) * 256
        previous = torch.arange(chunk_start, total // 16, 2, device="cpu") - 1
        queries = keys.index_select(1, previous.clamp_min(0))
        queries = queries.masked_fill((previous < 0)[None, :, None], 0)
        require(torch.equal(q, queries[:, -1:]), "Wrong native query alignment")
    else:
        queries = q.contiguous()
    query = archive.hashes(queries, planes)[0, :, -1]
    # Match archive.shortlist's elementwise multiply and final-dimension reduction.
    scores = (q * keys[:, : p - 1]).sum(-1)[0]
    return rank(scores.tolist(), codes.tolist(), query.tolist())


def routes(table, planes, prompt, other, vocab):
    """Use the original paired replay as a strict comparison for all three decision records."""
    import torch
    from query_replay import replay

    require(prompt.ndim == 1 and 64 <= prompt.numel() <= 16352, "Invalid prompt size")
    native = replay._routes(table, planes, prompt, other, vocab)
    results = (
        search(table, planes, prompt[:-32], first=True),
        search(table, planes, prompt, first=False),
        search(table, planes, torch.cat((prompt[:-8], other)), first=False),
    )
    require(
        tuple(result.native() for result in results) == native,
        "Independent and native routes disagree",
    )
    return results

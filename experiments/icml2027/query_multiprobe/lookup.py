"""Single-row CPU search. The only score callback gathers at most 64 page vectors."""

from query_replay.binding import require
from .online import Index, DEPTH


def _means(table, ids):
    import torch
    from torch.nn.functional import normalize

    tokens = table.index_select(0, ids)
    require(torch.isfinite(tokens).all().item(), "Invalid token embedding")
    return normalize(tokens.view(-1, 16, table.size(1)).mean(1), dim=-1, eps=1e-6)


def _snapshot(indices, bank, q, planes, batch=1):
    import torch

    require(all(index.count == len(bank) for index in indices.values()), "Wrong legal archive")
    # Keep the reference GEMM geometry without loading any other query vectors.
    queries = q.new_zeros((1, batch, q.numel()))
    queries[0, -1] = q
    margins = (queries @ planes)[0, -1].view(4, 12).tolist()

    def score(ids):
        selected = bank.index_select(0, torch.tensor(ids, device="cpu", dtype=torch.long))
        return (selected * q).sum(-1).tolist()

    return {policy: index.read(margins, score) for policy, index in indices.items()}


def _first(table, planes, visible):
    """Only the first legal prefix is supplied. Hold back its last page for recency."""
    import torch
    from architecture import archive

    indices = {name: Index(name) for name in DEPTH}
    withheld = None
    pieces = []
    total = len(visible) + 32
    for start in range(0, len(visible), 4096):
        keys = _means(table, visible[start : start + 4096])
        pieces.append(keys)
        # The native write shape includes the opening block in its last chunk.
        width = (min(total, start + 4096) - start) // 16
        projected = keys.new_zeros((1, width, keys.size(1)))
        projected[0, : len(keys)] = keys
        codes = archive.hashes(projected, planes)[0, :, : len(keys)].T.tolist()
        for code in codes:
            if withheld is not None:
                for index in indices.values():
                    index.append(withheld)
            withheld = code
    pages = torch.cat(pieces, dim=0)
    last_blocks = ((total - 1) % 4096 + 1) // 32
    first = _snapshot(indices, pages[:-1], pages[-1], planes, last_blocks)
    return first, indices, pages, withheld


def bounded(table, planes, prompt, other, vocab):
    """Run the three policies at the four prespecified frontiers. No full scores or labels."""
    import torch
    from architecture import archive

    require(
        not torch.is_grad_enabled()
        and table.device.type
        == planes.device.type
        == prompt.device.type
        == other.device.type
        == "cpu"
        and table.dtype == planes.dtype == torch.float32
        and table.ndim == 2
        and planes.shape == (table.size(1), 48)
        and prompt.dtype == other.dtype == torch.long
        and prompt.ndim == 1
        and 64 <= len(prompt) <= 16352
        and len(prompt) % 32 == 0
        and other.shape == (8,)
        and 0 < vocab <= table.size(0),
        "Expected one aligned CPU prefix",
    )
    early = prompt[:-32]
    require(early.min().item() >= 0 and early.max().item() < vocab, "Invalid early token")
    first, indices, pages, withheld = _first(table, planes, early)

    for ids in (prompt[-32:], other):
        require(ids.min().item() >= 0 and ids.max().item() < vocab, "Invalid later token")
    require(not torch.equal(prompt[-8:], other), "Missing key edit")
    new = _means(table, prompt[-32:])
    common = _snapshot(indices, pages[:-1], new[1], planes)
    # Advance the append-only indices by exactly two legal pages. Match the
    # final write's matrix shape for the new page, leaving all other rows zero.
    width = ((len(prompt) - 1) % 4096 + 1) // 16
    write = pages.new_zeros((1, width, pages.size(1)))
    write[0, -2] = new[0]
    previous = archive.hashes(write, planes)[0, :, -2].tolist()
    for index in indices.values():
        index.append(withheld)
        index.append(previous)
    bank = torch.cat((pages, new[:1]), dim=0)
    later = _snapshot(indices, bank, new[1], planes)
    amended = _means(table, torch.cat((prompt[-16:-8], other)))[0]
    edited = _snapshot(indices, bank, amended, planes)
    return dict(first=first, common=common, next=later, edited=edited)

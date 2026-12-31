"""Derive a virtual query from three already visible 16-token pages."""

import torch
from torch.nn import functional as F


def _unique(equal, distance):
    # The nearest mismatch bounds the match at each possible placement.
    lengths = torch.where(equal, 12, distance).amin(-1)
    top, at = lengths.topk(2, dim=-1)
    longest = top[..., 0]
    return longest, at[..., 0], (longest >= 4) & (longest > top[..., 1])


def relay(recent, pages, valid):
    """Return the admission mask and a right-aligned cue, preserving vetoed queries."""
    if (
        recent.ndim < 1
        or recent.shape[-1] != 16
        or pages.shape != (*recent.shape[:-1], 2, 16)
        or valid.shape != pages.shape
        or recent.dtype != torch.long
        or pages.dtype != torch.long
        or valid.dtype != torch.bool
        or not (recent.device == pages.device == valid.device)
    ):
        raise ValueError("expected aligned long recent [...,16], pages and bool valid [...,2,16]")

    a, b = pages.unbind(-2)
    full = (recent >= 0).all(-1) & (valid & (pages >= 0)).all(-1).all(-1)
    slots = torch.arange(16, device=recent.device)
    step = slots[:12]

    # Nine windows end at exclusive offsets 4..12 in A. Match backwards
    # from each end and leave room for at least four more A tokens.
    endings = F.pad(a[..., :12], (8, 0), value=-1).unfold(-1, 12, 1)
    _, index, anchor = _unique(endings == recent[..., None, -12:], 11 - step)
    start = index + 4
    repeated = (b.unfold(-1, 4, 1) == recent[..., None, -4:]).all(-1).any(-1)

    # Match forwards from that exact offset. B[15] is reserved as a
    # possible next token. No comparison with its value guides the match.
    source = start[..., None] + step
    run = a.gather(-1, source.clamp_max(15))
    windows = F.pad(b[..., :15], (0, 8), value=-1).unfold(-1, 12, 1)
    equal = (windows == run[..., None, :]) & (source < 16).unsqueeze(-2)
    length, _, linked = _unique(equal, step)

    # Check only adjacent pairs inside the winning run. The padding and
    # any trailing material in A must have no effect on this veto.
    same = run[..., :, None] == recent[..., None, :]
    overlap = (same[..., :-1, :-1] & same[..., 1:, 1:]).any(-1)
    seen = (overlap & (step[1:] < length[..., None])).any(-1)
    mask = full & anchor & linked & ~repeated & ~seen
    offset = slots + length[..., None] - 16
    virtual = run.gather(-1, offset.clamp_min(0)).masked_fill(offset < 0, -1)
    return mask, torch.where(mask[..., None], virtual, recent)

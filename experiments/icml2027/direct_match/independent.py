"""Independent lexical fallback audit from a complete clean prefix."""

from collections import Counter

import numpy as np


def _require_ids(x, minimum):
    if (
        type(x) is not np.ndarray
        or x.ndim != 1
        or x.dtype != np.int64
        or (x < minimum).any()
        or (x >= 1 << 18).any()
    ):
        raise ValueError("expected a vector of 18-bit int64 IDs")


def _alignment(query, sources):
    """Search literal substrings from longest to shortest and count both offsets."""
    # Runs shorter than five IDs cannot contain four distinct adjacent pairs.
    for width in range(16, 4, -1):
        counts = Counter(query[i : i + width] for i in range(17 - width))
        winner = None
        for page in sources:
            for end in range(width, 17):
                run = page[end - width : end]
                hits = counts[run]
                if hits:
                    if hits > 1 or winner is not None:
                        return None
                    winner = run, page[end : end + 4]
        if winner is not None:
            return winner
    return None


def _bucket(left, right):
    """Scalar reference on Python integers."""
    return ((left * 1_000_003) ^ (right * 104_729)) % (1 << 20)


def reconstruct(prefix, positions, proposals):
    """Return local acceptance, singleton acceptance and distinct frequency probes.

    Positions are zero-based page numbers. Only a locally accepted proposal
    triggers the independent recount over all earlier complete pages.
    """
    _require_ids(prefix, 0)
    _require_ids(proposals, -1)
    if not 64 <= prefix.size <= 16384 or prefix.size % 32 or proposals.shape != (4,):
        raise ValueError("expected complete prefix blocks and four proposals")
    pages = prefix.reshape(-1, 16)
    if (
        type(positions) is not tuple
        or len(positions) != 2
        or any(type(i) is not int or not 0 <= i < len(pages) - 1 for i in positions)
        or positions[0] == positions[1]
    ):
        raise ValueError("expected two distinct older page numbers")

    query = tuple(pages[-1].tolist())
    sources = tuple(tuple(pages[i].tolist()) for i in positions)
    best = _alignment(query, sources)
    if best is None:
        return False, False, 0
    run, continuation = best
    pairs = set(zip(run, run[1:]))
    if len(pairs) < 4 or continuation != tuple(proposals.tolist()):
        return False, False, 0

    # Hash only after checking distinct raw pairs. An internal collision reduces
    # the probe count. A collision on another page can block the singleton rule.
    buckets = {_bucket(a, b) for a, b in pairs}
    older = pages[:-1]
    codes = ((older[:, :-1] * 1_000_003) ^ (older[:, 1:] * 104_729)) & 0xFFFFF
    counts = [np.count_nonzero((codes == k).any(axis=1)) for k in buckets]
    if min(counts) < 1:
        raise ValueError("matched pair absent from reconstructed history")
    return True, bool(max(counts) == 1), len(counts)

"""Propose an address from a lexical pair and its visible query page alone."""

import numpy as np


PAGE = 16


def _checked(page):
    if (page < 0).any() or (page >= 1 << 18).any():
        raise ValueError("invalid token ID on a consulted page")
    return page


def match(prefix, pair):
    """Return the unique source, offset, length, query offset and four following IDs.

    Page numbers are absolute and zero-based. A missing slot (-1) supplies no
    evidence. Each alignment stays inside one nominated page and the final page.
    """
    if (
        type(prefix) is not np.ndarray
        or prefix.dtype != np.int64
        or prefix.ndim != 1
        or prefix.size < PAGE
        or prefix.size % PAGE
    ):
        raise ValueError("expected complete pages of int64 IDs")
    visible = prefix.size // PAGE - 1
    if (
        type(pair) is not tuple
        or len(pair) != 2
        or any(type(i) is not int or not -1 <= i < visible for i in pair)
        or (pair[0] == pair[1] and pair[0] >= 0)
    ):
        raise ValueError("expected distinct historical pages or missing slots")

    query = _checked(prefix[-PAGE:])
    positions = tuple(i for i in pair if i >= 0)
    if not positions:
        return None
    pages = np.stack([_checked(prefix[i * PAGE : (i + 1) * PAGE]) for i in positions])

    # Track every start in both pages. A run extends when the next source
    # and query IDs agree. Ties include alignments with no continuation.
    equal = pages[:, :, None] == query
    runs = equal
    length = 1
    while length < PAGE:
        extended = runs[:, :-1, :-1] & equal[:, length:, length:]
        if not extended.any():
            break
        runs = extended
        length += 1
    if length < 5 or np.count_nonzero(runs) != 1:
        return None

    slot, start, query_start = np.argwhere(runs)[0].tolist()
    end = start + length
    if end + 4 > PAGE:
        return None
    run = pages[slot, start:end].tolist()
    if len(set(zip(run, run[1:]))) < 4:
        return None
    address = tuple(pages[slot, end : end + 4].tolist())
    return positions[slot], start, length, query_start, address

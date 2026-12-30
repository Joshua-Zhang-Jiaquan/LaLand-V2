"""Prefix-only lexical fallback for a declined joint switch."""

from typing import NamedTuple

import numpy as np

from bridge_probe.index import BUCKETS, PAGE, _hash, _pairs


class Match(NamedTuple):
    local: bool
    singleton: bool
    probes: int


_DECLINE = Match(False, False, 0)
_BITS = 20


def _ids(x, shape, minimum=0):
    if (
        type(x) is not np.ndarray
        or x.shape != shape
        or x.dtype != np.int64
        or (x < minimum).any()
        or (x >= BUCKETS).any()
    ):
        raise ValueError("invalid lexical IDs")


def decide(visible, pages, proposals, frequency) -> Match:
    """Check one exact alignment and consult only its distinct historical buckets."""
    _ids(visible, (PAGE,))
    _ids(pages, (2, PAGE))
    _ids(proposals, (4,), -1)
    if (
        type(frequency) is not np.ndarray
        or frequency.shape != (1 << _BITS,)
        or frequency.dtype != np.uint16
    ):
        raise ValueError("expected the 20-bit historical page counts")
    if (proposals == -1).any():
        return _DECLINE

    # Each true entry names the page and both starts of a run of this length.
    # Joining adjacent diagonals never crosses the boundary between source pages.
    aligned = pages[:, :, None] == visible
    length = 1
    while length < PAGE:
        longer = aligned[:, :-1, :-1] & aligned[:, 1:, 1:]
        if not longer.any():
            break
        aligned = longer
        length += 1
    if length < 5 or np.count_nonzero(aligned) != 1:
        return _DECLINE

    page, start, _ = np.unravel_index(aligned.argmax(), aligned.shape)
    end = start + length
    if end + 4 > PAGE or not np.array_equal(pages[page, end : end + 4], proposals):
        return _DECLINE
    pairs = np.unique(_pairs(pages[page, start:end]))
    if len(pairs) < 4:
        return _DECLINE

    # Two distinct matched pairs may share a bucket on the same source page.
    buckets = np.unique(_hash(pairs, bits=_BITS))
    counts = frequency[buckets]
    if (counts == 0).any():
        raise ValueError("matched source absent from historical counts")
    return Match(True, bool((counts == 1).all()), len(buckets))

"""Bounded singleton verification on the existing historical two-slot postings."""

from typing import NamedTuple

import numpy as np

from bridge_probe.conditional import ConditionalIndex
from bridge_probe.index import BUCKETS, CAPACITY, PAGE, _hash, _pairs


class Result(NamedTuple):
    original: bool
    bounded: bool
    pairs: int
    buckets: int
    posting_rows: int
    raw_pages: int
    overflow: bool


_BITS = 20
_ROWS = 1 << _BITS


def _array(value, shape, dtype):
    return (
        isinstance(value, np.ndarray)
        and not np.ma.isMaskedArray(value)
        and value.shape == shape
        and value.dtype == dtype
    )


def _checked_pairs(ids):
    if (ids < 0).any() or (ids >= BUCKETS).any():
        raise ValueError("invalid raw IDs")
    return _pairs(ids)


def assess(index, source, start, length):
    """Check an already aligned run. The visible page stays outside the history.

    The index must represent the same committed prefix throughout this call.
    Check all observed witnesses. A bounded read cannot detect an omitted hit
    on an unobserved page if the index itself is stale.
    """
    size = getattr(index, "size", None)
    depth = getattr(index, "depth", None)
    bits = getattr(index, "bucket_bits", None)
    if not (
        isinstance(index, ConditionalIndex)
        and all(type(x) is int for x in (size, depth, bits, source, start, length))
        and depth == 2
        and bits == _BITS
        and 2 <= size <= CAPACITY
        and 0 <= source < size - 1
        and 5 <= length <= 12
        and 0 <= start <= PAGE - 4 - length
        and _array(getattr(index, "tokens", None), (CAPACITY, PAGE), np.int32)
        and _array(getattr(index, "frequency", None), (_ROWS,), np.uint16)
        and _array(getattr(index, "postings", None), (_ROWS, 2), np.uint16)
    ):
        raise ValueError("invalid historical index or run")

    pairs = np.unique(_checked_pairs(index.tokens[source, start : start + length]))
    if len(pairs) < 4:
        raise ValueError("need four distinct adjacent pairs")
    buckets = np.unique(_hash(pairs, bits=_BITS))
    counts = index.frequency[buckets]
    if (counts == 0).any() or (counts >= size).any():
        raise ValueError("impossible historical page count")
    if (counts > 2).any():
        return Result(False, False, len(pairs), len(buckets), 0, 0, True)

    repeated = counts == 2
    rows = buckets[repeated]
    if not len(rows):
        return Result(True, True, len(pairs), len(buckets), 0, 0, False)

    # Entries encode page number plus one, newest first. Decode in signed space.
    posted = index.postings[rows].astype(np.int64) - 1
    newest, older = posted.T
    if not (
        (older >= 0).all()
        and (older < newest).all()
        and (newest < size - 1).all()
        and ((newest == source) | (older == source)).all()
    ):
        raise ValueError("invalid two-page posting")
    other = np.where(newest == source, older, newest)
    pages = np.unique(other)
    candidates = _checked_pairs(index.tokens[pages])

    # Verify each posting's witness, including contradictions in other target
    # buckets on pages already fetched. This performs no additional index reads.
    owner = np.full(len(buckets), -1, dtype=np.int64)
    owner[repeated] = other
    hits = (_hash(candidates, bits=_BITS)[:, :, None] == buckets).any(axis=1)
    if not np.array_equal(hits, pages[:, None] == owner):
        raise ValueError("raw evidence disagrees with posting")
    unique = not (candidates[:, :, None] == pairs).any()
    return Result(False, unique, len(pairs), len(buckets), len(rows), len(pages), False)

"""Test full-phrase uniqueness with one minimum-frequency posting."""

from typing import NamedTuple

import numpy as np

from bridge_probe.conditional import ConditionalIndex
from bridge_probe.index import BUCKETS, CAPACITY, PAGE, _hash, _pairs


class Result(NamedTuple):
    one: bool
    two: bool
    pairs: int
    buckets: int
    minimum: int
    selected: int
    posting_rows: int
    raw_one: int
    raw_two: int


_BITS = 20
_ROWS = 1 << _BITS


def _array(x, shape, dtype):
    return (
        isinstance(x, np.ndarray)
        and not np.ma.isMaskedArray(x)
        and x.shape == shape
        and x.dtype == dtype
    )


def _adjacent(ids):
    if (ids < 0).any() or (ids >= BUCKETS).any():
        raise ValueError("invalid historical IDs")
    return _pairs(ids)


def assess(index, source, start, length):
    """Assess an eligible source run in a single committed index snapshot.

    A bounded lookup can validate observed metadata and witnesses only.
    The caller supplies the alignment and the current complete index.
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
        raise ValueError("invalid historical index or source run")

    run = index.tokens[source, start : start + length]
    pairs = _adjacent(run)
    distinct = len(set(pairs.tolist()))
    if distinct < 4:
        raise ValueError("need four distinct adjacent pairs")
    # Preserve source order through repeated bigrams and hash collisions.
    buckets = np.array(list(dict.fromkeys(_hash(pairs, bits=_BITS).tolist())), dtype=np.intp)
    counts = index.frequency[buckets]
    if (counts == 0).any() or (counts >= size).any():
        raise ValueError("impossible historical frequency")
    first = int(counts.argmin())
    minimum, selected = int(counts[first]), int(buckets[first])
    stats = (distinct, len(buckets), minimum, selected)
    if minimum == 1 or minimum > 3:
        return Result(minimum == 1, minimum == 1, *stats, 0, 0, 0)

    # Decode page plus one in signed arithmetic. At count three a missing
    # historical page must precede the second retained page.
    newest, older = (int(x) - 1 for x in index.postings[selected])
    if not minimum - 2 <= older < newest < size - 1:
        raise ValueError("invalid posting order or historical page")
    retained = source in (newest, older)
    if minimum == 2 and not retained:
        raise ValueError("posting omits the source")
    if minimum == 3:
        if retained:
            return Result(False, False, *stats, 1, 0, 0)
        if source >= older:
            raise ValueError("source must precede both retained pages")

    # Fetch every witness before deciding. Never join the two pages.
    pages = np.array([p for p in (newest, older) if p != source], dtype=np.intp)
    raw = index.tokens[pages]
    codes = _hash(_adjacent(raw), bits=_BITS)
    observed = 1 + (codes[:, :, None] == buckets).any(axis=1).sum(axis=0)
    unseen = size - 1 - minimum
    if (
        observed[first] != minimum
        or (counts < observed).any()
        or (counts > observed + unseen).any()
    ):
        raise ValueError("posting and raw evidence disagree")
    windows = np.lib.stride_tricks.sliding_window_view(raw, length, axis=1)
    unique = not (windows == run).all(axis=-1).any()
    return Result(minimum == 2 and unique, unique, *stats, 1, int(minimum == 2), len(pages))

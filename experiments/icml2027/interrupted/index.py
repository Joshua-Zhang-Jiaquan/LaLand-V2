"""Segment-local suffix postings for an external 16-token context.

Each result is (exact, short). Exact rows hold (position, ID, length).
Short is a triple of rows of (position, ID) for lengths 1, 2 and 3, empty
on an exact match. The successor must belong to the same segment as the key.
"""
from bisect import bisect_left

import numpy as np

from backoff_state import EMPTY
from copy_path import LIMIT

__all__ = ("Index", "scan", "shift", "merge")
_OPENING = 12_288
_BITS = 18
_WORD = np.dtype("<u4")


def _validate(ids, sizes):
    if (type(ids) is not np.ndarray or ids.ndim != 1 or ids.size not in sizes
            or ids.dtype != _WORD or int(ids.max()) >= LIMIT):
        raise ValueError("expected a complete uint32 token vector in the vocabulary")


def _stage(words, ranks, k):
    """Build level k from all suffix ranks, including positions evicted below."""
    # Successors descend from N-1 to k. The previous rank is below 2**14,
    # so its concatenation with the next older 18-bit ID fits in a uint32.
    keys = (ranks[:-1] << _BITS) | words[-k-1::-1]
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    first = np.r_[True, sorted_keys[1:] != sorted_keys[:-1]]
    starts = np.flatnonzero(first)
    unique = sorted_keys[starts]
    rank = np.empty_like(keys)
    # Map every position back to its equal-key run, retaining only the
    # first four positions of that run for lookups at this level.
    sorted_rank = np.cumsum(first) - 1
    rank[order] = sorted_rank
    col = np.arange(len(order)) - starts[sorted_rank]
    keep = col < 4
    posts = np.full((len(starts), 4), -1, dtype=np.int16)
    posts[sorted_rank[keep], col[keep]] = len(words) - 1 - order[keep]
    return rank, (memoryview(unique.tobytes()).cast("I"), memoryview(posts.tobytes()).cast("h"))


class Index:
    """Immutable typed key and position buffers for one completed opening."""

    __slots__ = ("_words", "_tables")

    def __init__(self, opening):
        _validate(opening, (_OPENING,))
        self._words = memoryview(opening.astype(np.uint32, copy=False).tobytes()).cast("I")
        words = np.asarray(self._words)
        ranks = np.zeros(_OPENING, dtype=np.uint32)
        tables = []
        for k in range(1, 5):
            ranks, table = _stage(words, ranks, k)
            tables.append(table)
        self._tables = tuple(tables)

    @property
    def nbytes(self):
        """Stored typed bytes, excluding object headers and build/query scratch."""
        return self._words.nbytes + sum(k.nbytes + p.nbytes for k, p in self._tables)

    def lookup(self, context):
        """At most four binary searches and 4 × 12 further ID comparisons."""
        _validate(context, (16,))
        query = context.tolist()
        words = self._words
        rank = 0
        hits = []
        for k, (keys, positions) in enumerate(self._tables, 1):
            key = (rank << _BITS) | query[-k]
            rank = bisect_left(keys, key)
            if rank == len(keys) or keys[rank] != key:
                break
            hits.append((positions, rank * 4))

        if len(hits) == 4:
            exact = []
            positions, start = hits[-1]
            for j in range(start, start + 4):
                p = positions[j]
                if p < 0:
                    break
                length = 4
                limit = min(16, p)
                while length < limit and words[p-1-length] == query[-1-length]:
                    length += 1
                exact.append((p, words[p], length))
            return tuple(exact), EMPTY

        rows = [(), (), ()]
        for i, (positions, start) in enumerate(hits):
            row = []
            for j in range(start, start + 4):
                p = positions[j]
                if p < 0:
                    break
                row.append((p, words[p]))
            rows[i] = tuple(row)
        return (), tuple(rows)

    def rotate(self, postings):
        """Replace only successors. Call before shifting local positions."""
        def value(p):
            if type(p) is not int or not 0 <= p < _OPENING:
                raise ValueError("rotation needs an opening-local position")
            return self._words[(p + _OPENING // 2) % _OPENING]

        exact, short = postings
        if exact:
            return tuple((p, value(p), length) for p, _, length in exact), EMPTY
        return (), tuple(tuple((p, value(p)) for p, _ in row) for row in short)


def scan(opening, context):
    """Independent exhaustive oracle without concatenation or rank tables."""
    _validate(opening, (_OPENING, 4096))
    _validate(context, (16,))
    matches = np.flatnonzero(opening[:-1] == context[-1]) + 1
    if not matches.size:
        return (), EMPTY
    rows = [(), (), ()]
    for k in (1, 2, 3):
        rows[k-1] = tuple((p, int(opening[p])) for p in matches[:-5:-1].tolist())
        # The next key needs k+1 *local* tokens before the successor.
        if matches[0] == k:
            matches = matches[1:]
        matches = matches[opening[matches-k-1] == context[-k-1]]
        if not matches.size:
            return (), tuple(rows)

    exact = []
    for p in matches[:-5:-1].tolist():
        n = min(16, p)
        diff = np.flatnonzero(opening[p-n:p] != context[-n:])
        length = n - 1 - int(diff[-1]) if diff.size else n
        exact.append((p, int(opening[p]), length))
    return tuple(exact), EMPTY


def shift(postings, offset):
    """Map a segment-local result to common coordinates without changing IDs."""
    if type(offset) is not int or offset < 0:
        raise ValueError("expected a nonnegative integer offset")
    exact, short = postings
    if exact:
        return tuple((p + offset, y, length) for p, y, length in exact), EMPTY
    return (), tuple(tuple((p + offset, y) for p, y in row) for row in short)


def merge(segments):
    """Combine already shifted nonoverlapping segments, oldest first.

    Local caps suffice since each discarded occurrence already has at least
    four newer matches in its own segment. No keys or lengths are recomputed.
    """
    if type(segments) is not tuple:
        raise ValueError("expected a tuple of chronological segments")
    exact = ()
    rows = [(), (), ()]
    upper = -1
    for matches, short in segments:
        if matches:
            if matches[-1][0] <= upper:
                raise ValueError("expected oldest segment first")
            upper = matches[0][0]
            exact = (matches + exact)[:4]
        else:
            newest = upper
            for i, row in enumerate(short):
                if row:
                    if row[-1][0] <= upper:
                        raise ValueError("expected oldest segment first")
                    newest = max(newest, row[0][0])
                    if not exact:
                        rows[i] = (row + rows[i])[:4]
            upper = newest
    return (exact, EMPTY) if exact else ((), tuple(rows))

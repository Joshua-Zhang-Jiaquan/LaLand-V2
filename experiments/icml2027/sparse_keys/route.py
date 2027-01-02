"""Refine selected M codes while preserving the full reader's accumulation order."""

import numpy as np

from rate_archive import codec

__all__ = ("ARMS", "slots", "scores")
ARMS = ("S", "C", "P", "Stride", "Recent", "Rotate", "Cascade")


def slots(early, name):
    """Select events per query from normalized FP32 scores after byte 63.

    S and the first Cascade pass rank by decreasing score then increasing
    event position. Rotate shifts those positions in S rank order. Recent
    and Stride return chronological positions. C and P have no selection.
    """
    codec._require(type(name) is str and name in ARMS and name not in ("C", "P"),
                   "expected a selective arm")
    codec._require(type(early) is np.ndarray and early.dtype == np.float32 and early.ndim == 2
                   and len(early) > 0 and early.shape[1] > 0 and early.shape[1] % 24 == 0
                   and np.isfinite(early).all(), "invalid coarse scores")
    m, n = early.shape
    k = 3 * n // 8 if name == "Cascade" else n // 6
    if name in ("Stride", "Recent"):
        positions = np.arange(5, n, 6) if name == "Stride" else np.arange(n - k, n)
        return np.broadcast_to(positions, (m, k)).copy()
    # The input columns are chronological, so stable sorting resolves ties.
    chosen = np.argsort(-early, axis=1, kind="stable")[:, :k].copy()
    if name == "Rotate":
        chosen = (chosen + n // 2) % n
    return chosen


def _tables(query, block, count):
    cols, _, lookup = block
    parts = query[:, cols].reshape(len(query), len(lookup), -1).transpose(1, 0, 2)
    return parts[:count] @ lookup[:count]


def _read(codes, start, stop, selected):
    """The only access to event bytes. Never materialize unselected tails."""
    if selected is None:
        return codes[:, start:stop].T
    return codes[selected, start:stop].transpose(2, 0, 1)


def _add(sums, codes, start, tables, selected=None):
    """Add one consecutive byte range, visiting each selected event once per byte."""
    packet = _read(codes, start, start + len(tables), selected)
    if selected is None:
        scratch = np.empty_like(sums)
        for table, byte in zip(tables, packet, strict=True):
            np.take(table, byte, axis=1, out=scratch, mode="clip")
            sums += scratch
    else:
        rows = np.arange(len(sums))[:, None]
        partial = sums[rows, selected]
        for table, byte in zip(tables, packet, strict=True):
            partial += table[rows, byte]
        sums[rows, selected] = partial


def _narrow(sums, selected):
    """Choose n/8 among the 3n/8 candidates by the updated normalized FP32 dot."""
    rows = np.arange(len(sums))[:, None]
    updated = codec._finish(sums[rows, selected])
    # Cascade candidates are in coarse rank order. Break new ties using the
    # original positions, including ties at the refinement cutoff.
    order = np.lexsort((selected, -updated), axis=1)
    return selected[rows, order[:, :sums.shape[1] // 8]]


def scores(book, codes, q, name):
    """Compute FP32 query-by-event scores for the M archive, in batches of 32.

    C gathers bytes [0,64) for all events. P extends every event to 80.
    Other arms first gather 64 bytes everywhere, then add bytes [64,80)
    and [80,160) only at their selected positions. Ranking uses rounded
    copies. Every new byte increments the original FP64 sum. Skipping a
    coordinate contributes zero to the centered part of the score.
    """
    codec._require(type(name) is str and name in ARMS, "unknown arm")
    codec._require(type(book) is codec.Book and book.name == "M", "expected an M book")
    codec._require(type(codes) is np.ndarray and codes.dtype == np.uint8 and codes.ndim == 2
                   and len(codes) > 0 and len(codes) % 24 == 0 and codes.shape[1] == 160,
                   "expected complete groups of 24 packed M events")
    # Keep the same FP64 projection and mean offset as the frozen reader.
    directions, offset = codec._query(book, q)
    blocks = codec._tables(book)
    front = next(blocks)
    tail = next(blocks) if name not in ("C", "P") else None
    out = np.empty((len(q), len(codes)), dtype=np.float32)
    for i in range(0, len(q), 32):
        sl = slice(i, i + 32)
        sums = np.broadcast_to(offset[sl], out[sl].shape).copy()
        tables = _tables(directions[sl], front, 64 if name == "C" else 80)
        _add(sums, codes, 0, tables[:80 if name == "P" else 64])
        if tail is not None:
            chosen = slots(codec._finish(sums.copy()), name)
            _add(sums, codes, 64, tables[64:], chosen)
            if name == "Cascade":
                chosen = _narrow(sums, chosen)
            _add(sums, codes, 80, _tables(directions[sl], tail, 80), chosen)
        out[sl] = codec._finish(sums)
    return out

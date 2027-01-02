"""Verification only. The production route never calls these full reads."""

import numpy as np

from archive_read import _need
from rate_archive import codec

from . import ARMS


def prefixes(book, values, queries):
    """Mute suffix coordinates of M in a dense table oracle. Never rank during scoring."""
    _need(type(book) is codec.Book and book.name == "M", "expected M")
    result = {}
    for limit in (128, 160, 480):
        parts = []
        start = 0
        for block in book.blocks:
            levels = block.levels.copy()
            levels[max(0, limit - start):] = 0.
            parts.append(codec.Block(block.bits, block.edges, levels))
            start += len(levels)
        muted = codec.Book("M", book.mean, book.axes, tuple(parts))
        result[limit] = codec.scores(muted, values, queries)
    return result


def check(path, actual, dense):
    """Construct masks independently from the unrestricted prefix arrays."""
    _need(type(path) is str and path in ARMS, "unknown read")
    _need(type(dense) is dict and set(dense) == {128, 160, 480}
          and type(actual) is np.ndarray and actual.ndim == 2, "bad reference")
    m, n = actual.shape
    _need(m > 0 and n > 0 and n % 24 == 0, "invalid shape")
    for scores in (actual, *dense.values()):
        _need(type(scores) is np.ndarray and scores.shape == actual.shape
              and scores.dtype == np.float32 and np.isfinite(scores).all(), "bad scores")
    ix = np.arange(n)
    for i in range(m):
        early, partial, full = (dense[k][i] for k in (128, 160, 480))
        ref = early.copy()
        if path == "P":
            ref = partial
        elif path != "C":
            rank = np.lexsort((ix, -early))
            selected = rank[:n // 6]
            if path == "Stride":
                selected = ix[(ix + 1) % 6 == 0]
            elif path == "Recent":
                selected = ix[ix >= n - n // 6]
            elif path == "Rotate":
                selected = (selected + n // 2) % n
            elif path == "Cascade":
                mask = np.zeros(n, bool)
                mask[rank[:3 * n // 8]] = True
                ref[mask] = partial[mask]
                order = np.lexsort((ix, -partial, ~mask))
                selected = order[:n // 8]
                _need(np.all(mask[selected]) and mask.sum() == 3 * n // 8,
                      "incorrect refinement subset")
            k = n // 8 if path == "Cascade" else n // 6
            _need(len(set(selected.tolist())) == k, "incorrect selection count")
            ref[selected] = full[selected]
        _need(actual[i].tobytes() == ref.tobytes(), "address mismatch")
    return m * n

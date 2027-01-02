"""Translate global word columns to a causal local semantic address space."""

from dataclasses import dataclass

import numpy as np

__all__ = ["mapping"]

_SLOTS = 62
_TOLERANCE = 2e-11


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _integer(value):
    _require(
        isinstance(value, (int, np.integer)) and not isinstance(value, bool),
        "expected an integer dimension",
    )
    return int(value)


@dataclass(frozen=True, slots=True, eq=False)
class _Mapping:
    ordinal: np.ndarray
    words: np.ndarray
    local_full: np.ndarray
    _inverse: np.ndarray
    _global_counts: np.ndarray
    _local_counts: np.ndarray

    @property
    def width(self):
        return len(self.words)

    def select(self, ids):
        """Translate 62 global slots per query, preserving every empty slot."""
        _require(
            isinstance(ids, np.ndarray)
            and ids.dtype == np.int32
            and ids.shape == (len(self._global_counts), _SLOTS),
            "expected an n by 62 int32 selection",
        )
        _require(
            not (ids < -1).any() and not (ids >= self._global_counts[:, None]).any(),
            "invalid or not yet visible global column",
        )
        ordered = np.sort(ids, axis=1)
        _require(
            not ((ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])).any(),
            "duplicate global column",
        )
        # The extra sentinel entry maps -1 to -1. A globally known word may
        # be outside the crop or about to appear locally for the first time.
        local = np.ascontiguousarray(self._inverse[ids])
        local[local >= self._local_counts[:, None]] = -1
        return local

    def lift(self, matrix):
        """Scatter normalized local semantic probabilities into full columns."""
        n = len(self._local_counts)
        _require(
            isinstance(matrix, np.ndarray)
            and matrix.dtype == np.float64
            and matrix.shape == (n, self.width),
            "expected an n by width FP64 matrix",
        )
        _require(
            np.isfinite(matrix).all()
            and matrix.min() >= 0.0
            and matrix.max() <= 1.0 + _TOLERANCE
            and np.allclose(matrix.sum(axis=1), 1.0, atol=_TOLERANCE, rtol=0),
            "expected finite normalized probabilities",
        )
        for row, count in zip(matrix, self._local_counts, strict=True):
            _require(not row[count:].any(), "mass on a locally invisible word")
        out = np.zeros((n, len(self._inverse) - 1), dtype=np.float64)
        out[:, self.words] = matrix
        return out


def mapping(full_ord, vocabulary, local=4096, n=256):
    """Map a 16K first-occurrence trace to its last local positions, including n labels.

    The vocabulary consists of all columns through the penultimate position.
    The final position may be -1 and is excluded from both dictionaries.
    """
    vocabulary, local, n = map(_integer, (vocabulary, local, n))
    _require(
        isinstance(full_ord, np.ndarray) and full_ord.ndim == 1 and full_ord.dtype == np.int32,
        "expected a one-dimensional int32 trace",
    )
    size = len(full_ord)
    _require(
        1 <= n < local <= size <= 16384 and 1 <= vocabulary < size,
        "invalid history or vocabulary dimensions",
    )
    columns, first = np.unique(full_ord[:-1], return_index=True)
    _require(
        np.array_equal(columns, np.arange(vocabulary))
        and (first[1:] > first[:-1]).all()
        and -1 <= full_ord[-1] < vocabulary,
        "invalid global first-occurrence order or final column",
    )

    local_full = full_ord[-local:].copy(order="C")
    local_first = np.sort(np.unique(local_full[:-1], return_index=True)[1])
    words = local_full[local_first]
    inverse = np.full(vocabulary + 1, -1, dtype=np.int32)
    inverse[words] = np.arange(len(words), dtype=np.int32)
    ordinal = inverse[local_full]

    # First-occurrence order makes the visible columns a contiguous prefix.
    # A first occurrence exactly at the query belongs to the next prediction.
    global_counts = np.searchsorted(first, np.arange(size - n, size), side="left")
    local_counts = np.searchsorted(local_first, np.arange(local - n, local), side="left")
    arrays = ordinal, words, local_full, inverse, global_counts, local_counts
    for a in arrays:
        a.flags.writeable = False
    return _Mapping(*arrays)

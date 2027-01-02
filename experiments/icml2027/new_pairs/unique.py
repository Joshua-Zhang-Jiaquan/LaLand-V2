"""Page-exclusive types with a causal, exact bigram exclusion.

An ID assigned to page j occurs nowhere else in the bank. For a fixed
preceding ID u, blocking the observed successors on j therefore blocks
every occurrence of that bigram in the bank. No pair crosses a seam.
"""

from dataclasses import dataclass

import numpy as np

__all__ = ("Index",)
_VOCAB = 248_070
_SHARED = 255


def _token(x):
    if type(x) is not int or not 0 <= x < _VOCAB:
        raise ValueError("expected a vocabulary ID as a Python int")


def _freeze(a):
    return np.frombuffer(a.tobytes(), dtype=a.dtype)


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class _View:
    """The normalizers depend only on the bank and the preceding visible ID."""

    sizes: tuple[int, ...]
    excluded: tuple[int, ...]
    _prefix: int
    _owners: np.ndarray
    _row: np.ndarray

    def owner(self, v):
        """Return a zero-based page only for an allowed exclusive type."""
        _token(v)
        j = int(self._owners[v])
        if not j:
            return None
        if self.excluded[j-1]:
            key = np.uint64(self._prefix | (j << 18) | v)
            i = self._row.searchsorted(key)
            if i < len(self._row) and self._row[i] == key:
                return None
        return j - 1


class Index:
    """One owner byte per token, one size per page and unique packed triples."""

    __slots__ = ("_owners", "_sizes", "_pairs")

    def __init__(self, pages):
        if type(pages) is not tuple or len(pages) not in (22, 23):
            raise ValueError("expected a tuple of 22 or 23 pages")
        owners = np.zeros(_VOCAB, dtype=np.uint8)
        for j, page in enumerate(pages, 1):
            if (type(page) is not np.ndarray or page.shape != (12_288,)
                    or page.dtype != np.dtype("<u4") or int(page.max()) >= _VOCAB):
                raise ValueError("invalid uint32 opening")
            ids = np.unique(page)
            owners[ids] = np.where(owners[ids] == 0, j, _SHARED)
        owners[owners == _SHARED] = 0
        sizes = np.bincount(owners, minlength=len(pages)+1)[1:].astype(np.uint16)

        # Use 18 bits each for u and v and 5 for the one-based page ID.
        # Count a type at most once for a given predecessor, even in a run.
        chunks = []
        for j, page in enumerate(pages, 1):
            keep = owners[page[1:]] == j
            u = page[:-1][keep].astype(np.uint64)
            v = page[1:][keep]
            chunks.append((u << 23) | (j << 18) | v)
        self._owners = _freeze(owners)
        self._sizes = _freeze(sizes)
        self._pairs = _freeze(np.unique(np.concatenate(chunks)))

    @property
    def nbytes(self):
        """Persistent typed payload, excluding object headers and temporary views."""
        return self._owners.nbytes + self._sizes.nbytes + self._pairs.nbytes

    def lookup(self, u):
        """Before observing a target, find all exclusion counts by binary search."""
        _token(u)
        prefix = u << 23
        bounds = np.arange(1, len(self._sizes)+2, dtype=np.uint64) << 18
        cuts = self._pairs.searchsorted(np.uint64(prefix) | bounds)
        row = self._pairs[cuts[0]:cuts[-1]]
        return _View(tuple(self._sizes.tolist()), tuple(np.diff(cuts).tolist()),
                     prefix, self._owners, row)

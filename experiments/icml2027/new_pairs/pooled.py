"""Pool every page-local successor at the longest available suffix length."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np

from copy_path import LIMIT

__all__ = ("Index",)

_PAGE = 12_288
_WORD = np.dtype("<u4")


def _check(ids, length):
    if (type(ids) is not np.ndarray or ids.shape != (length,) or ids.dtype != _WORD
            or int(ids.max()) >= LIMIT):
        raise ValueError("expected a complete little-endian uint32 vector of vocabulary IDs")


@dataclass(frozen=True, slots=True, init=False, eq=False, repr=False)
class Index:
    """Two immutable uint32 buffers for a completed bank of 22 or 23 pages."""

    _words: np.ndarray
    _posts: np.ndarray

    def __init__(self, pages):
        if type(pages) is not tuple or len(pages) not in (22, 23):
            raise ValueError("expected a tuple of 22 or 23 pages")
        for page in pages:
            _check(page, _PAGE)

        # Immutable bytes isolate the bank from later edits to caller arrays.
        words = np.frombuffer(b"".join(page.tobytes() for page in pages), dtype=_WORD)
        # Each address points to the successor itself. The first four positions
        # of every page are ineligible, even after concatenation.
        posts = np.arange(words.size, dtype=_WORD).reshape(-1, _PAGE)[:, 4:].ravel()
        # lexsort treats the last column as primary, hence the oldest ID last.
        order = np.lexsort(tuple(words[posts-d] for d in (1, 2, 3, 4)))
        object.__setattr__(self, "_words", words)
        object.__setattr__(self, "_posts", np.frombuffer(posts[order].tobytes(), dtype=_WORD))

    @property
    def nbytes(self):
        """Retained typed bytes, excluding object headers and temporary work arrays."""
        return self._words.nbytes + self._posts.nbytes

    def lookup(self, context):
        """Return (length, sorted successor counts, four-token posting count)."""
        _check(context, 16)
        words, posts = self._words, self._posts
        key = context[-4:].tolist()

        def preceding(p):
            end = int(p)
            return words[end-4:end].tolist()

        lo = bisect_left(posts, key, key=preceding)
        if lo == len(posts) or preceding(posts[lo]) != key:
            return 0, (), 0
        hi = bisect_right(posts, key, lo=lo+1, key=preceding)
        hits = posts[lo:hi]
        length = 4
        for width in (8, 16):
            # The last half of the candidate suffix already matches. Reject
            # short page-local prefixes before indexing any earlier tokens.
            longer = hits[hits % _PAGE >= width]
            for lag in range(length + 1, width + 1):
                if not longer.size:
                    break
                longer = longer[words[longer-lag] == context[-lag]]
            if not longer.size:
                break
            hits, length = longer, width

        if hits.size == 1:
            counts = ((int(words[hits[0]]), 1),)
        else:
            ids, frequencies = np.unique(words[hits], return_counts=True)
            counts = tuple(zip(ids.tolist(), frequencies.tolist(), strict=True))
        return length, counts, hi - lo

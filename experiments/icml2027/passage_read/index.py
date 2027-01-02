"""Read a completed opening through short, distinct lexical postings."""

from dataclasses import dataclass
from heapq import nlargest

import numpy as np

__all__ = ("Index", "Read")

_VOCAB = 248_070
_HALF = 128
_LIMIT = 4
_UNIT = 1 << 20


def _tokens(x, lengths):
    if (type(x) is not np.ndarray or x.ndim != 1 or x.size not in lengths
            or x.dtype.kind not in "iu"):
        raise ValueError("expected an integer token vector of the prescribed length")
    # Validate in the input type before narrowing unsigned or wide integers.
    if int(x.min()) < 0 or int(x.max()) >= _VOCAB:
        raise ValueError("token outside vocabulary")
    return x


@dataclass(frozen=True, slots=True)
class Read:
    """Ranked key blocks and their marginal distribution over successor IDs."""

    blocks: tuple[int, ...]
    scores: tuple[int, ...]
    atoms: tuple[tuple[int, float], ...]


class Index:
    """Immutable opening payload. Supply the 128 IDs before the last 16 IDs."""

    __slots__ = ("_table", "_values")

    def __init__(self, opening):
        blocks = _tokens(opening, (12_288, 258_048)).reshape(-1, 2 * _HALF)
        values = np.array(blocks[:, _HALF:], dtype=np.uint32, order="C", copy=True)
        # Count all distinct key halves even after older postings are evicted.
        # At most 1,008 halves fit. Column zero is the count. Newest is first.
        table = np.zeros((_VOCAB, _LIMIT + 1), dtype=np.uint16)
        for b, key in enumerate(blocks[:, :_HALF]):
            unique = np.unique(key)
            table[unique, 2:] = table[unique, 1:-1]
            table[unique, 1] = b
            table[unique, 0] += 1
        table.setflags(write=False)
        values.setflags(write=False)
        self._table, self._values = table, values

    @property
    def nbytes(self):
        """Persistent NumPy payload in bytes, excluding object headers and scratch."""
        return self._table.nbytes + self._values.nbytes

    def read(self, query, *, rotated=False):
        """Retrieve from the same keys in both views. Rotate only value addresses."""
        if type(rotated) is not bool:
            raise ValueError("rotated must be boolean")
        query = _tokens(query, (_HALF,))
        scores = {}
        # Python integers keep all score and numerator arithmetic exact.
        for count, *postings in self._table[np.unique(query)].tolist():
            if count:
                credit = _UNIT // count
                for block in postings[:count]:
                    scores[block] = scores.get(block, 0) + credit
        if not scores:
            return Read((), (), ())
        blocks = tuple(nlargest(_LIMIT, scores, key=lambda b: (scores[b], b)))
        weights = tuple(scores[b] for b in blocks)
        size = len(self._values)
        offset = size // 2 if rotated else 0
        numerators = {}
        for b, weight in zip(blocks, weights):
            for word in self._values[(b + offset) % size].tolist():
                numerators[word] = numerators.get(word, 0) + weight
        denominator = _HALF * sum(weights)
        atoms = tuple((w, numerators[w] / denominator) for w in sorted(numerators))
        return Read(blocks, weights, atoms)

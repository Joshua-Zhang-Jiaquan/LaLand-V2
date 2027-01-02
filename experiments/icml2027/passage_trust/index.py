"""Flat, fixed-width vote read from the frozen earlier passage keys."""

from collections import Counter
from dataclasses import dataclass
from heapq import nlargest

import numpy as np

from passage_read.index import Index as Keys, _tokens


@dataclass(frozen=True, slots=True)
class Flat:
    votes: int
    blocks: tuple
    scores: tuple
    atoms: tuple


class Index(Keys):
    """Share the immutable array format. Do not compute weighted value masses."""

    __slots__ = ()

    def read(self, query, *, rotated=False):
        if type(rotated) is not bool:
            raise ValueError("boolean rotation required")
        query = _tokens(query, (128,))
        votes = 0
        score = {}
        # At most four recent postings per distinct word. Keep the original
        # full-document frequency even if some postings have been evicted.
        for n, *ids in self._table[np.unique(query)].tolist():
            if not n:
                continue
            weight = (1 << 20) // n
            for block in ids[:n]:
                votes += 1
                score[block] = score.get(block, 0) + weight
        blocks = tuple(nlargest(4, score, key=lambda b: (score[b], b)))
        if not blocks:
            return Flat(0, (), (), ())
        width = len(self._values)
        delta = width // 2 if rotated else 0
        # Each selected token has equal mass. The only statistic needed
        # once addresses are known is the total multiplicity per ID.
        take = [(b + delta) % width for b in blocks]
        ids = self._values[take].ravel()
        counts = Counter(ids.tolist())
        atoms = tuple((w, counts[w] / ids.size) for w in sorted(counts))
        return Flat(votes, blocks, tuple(score[b] for b in blocks), atoms)

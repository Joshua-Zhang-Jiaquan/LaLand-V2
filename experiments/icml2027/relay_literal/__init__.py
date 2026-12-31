"""Mechanical pointer continuation and a separate template-aware fixed offset."""

from typing import NamedTuple

import numpy as np

from bridge_probe.control import lexical
from one_index import oracle
from relay_transfer.score import _cue

METHODS = ("continuation", "fixed", "veto_fixed")


class Read(NamedTuple):
    pair: tuple
    cue: tuple
    continuation: tuple
    fixed: tuple

    @property
    def veto_fixed(self):
        return self.fixed if self.cue else ()


def addresses(prefix):
    """Independent scalar reconstruction of adaptive unigram bypass."""
    pages = prefix.reshape(-1, 16)
    a, b = oracle.direct(pages)
    query, first, second = (pages[i].tolist() for i in (-1, a, b))
    seen = set(oracle._grams(query, 2))
    triples = set(oracle._grams(query, 3))
    anchor = set(oracle._grams(first, 3))
    available = [t for t in anchor if t[:2] not in seen and t[1:] not in seen]
    f = len(triples & anchor)
    s = len(triples.intersection(oracle._grams(second, 3)))
    if f >= 2 and f > s and len(available) >= 2:
        return oracle.select(pages)
    return lexical(prefix)


def emission(prefix, pair):
    """The admission rule reserves one following token. Never wrap at page end."""
    if len(set(pair)) != 2 or not 0 <= min(pair) <= max(pair) < len(prefix) // 16 - 1:
        raise ValueError("nonhistorical pair")
    cue = tuple(map(int, _cue(prefix, pair)))
    second = tuple(map(int, prefix.reshape(-1, 16)[pair[1]]))
    out = ()
    if cue:
        n = len(cue)
        starts = [i for i in range(16 - n) if second[i : i + n] == cue]
        if len(starts) != 1:
            raise ValueError("non-unique continuation")
        start = starts[0] + n
        out = second[start : start + 4]
    return Read(tuple(map(int, pair)), cue, out, second[8:12])


def respond(prefix):
    x = np.asarray(prefix)
    if (
        x.ndim != 1
        or x.size < 64
        or x.size % 32
        or x.size > 524288
        or x.dtype.kind not in "iu"
        or not (x < 248070).all()
        or (x < 0).any()
    ):
        raise ValueError("expected a clean committed history of complete blocks")
    return emission(x, addresses(x))

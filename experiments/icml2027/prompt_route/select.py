"""Choose a single lexical page from the already accepted prompt.

Each token votes at most once per page. The universe stays at 23 slots
when one slot is removed. Only the remaining pages contribute to degrees.
For positive page frequency d, a token weighs floor(2**20 * (23-d) / d)
or one in flat mode. Rank by squared shared weight over page weight.
The common prompt factor cancels from the ranking.
"""

from collections import Counter
from fractions import Fraction

import numpy as np

__all__ = ("Synopsis", "scan")

_VOCAB = 248_070
_SLOTS = 23
_UNIT = 1 << 20


def _tokens(ids, size):
    if (type(ids) is not np.ndarray or ids.dtype != np.dtype("<u4")
            or ids.shape != (size,) or int(ids.max()) >= _VOCAB):
        raise ValueError("expected a complete uint32 token vector in the vocabulary")


def _pages(pages):
    if (type(pages) is not tuple or len(pages) != _SLOTS
            or sum(page is None for page in pages) > 1):
        raise ValueError("expected 23 page slots with at most one removal")
    for page in pages:
        if page is not None:
            _tokens(page, 12_288)


def _request(prompt, mode):
    if type(mode) is not str or mode not in ("weighted", "flat"):
        raise ValueError("expected weighted or flat")
    _tokens(prompt, 3_840)


def _freeze(values):
    return np.frombuffer(values.tobytes(), dtype=values.dtype)


class Synopsis:
    """One uint32 presence mask per ID and two fixed-length page normalizers."""

    __slots__ = ("_masks", "_weighted", "_flat")

    def __init__(self, pages):
        _pages(pages)
        masks = np.zeros(_VOCAB, dtype=np.uint32)
        degrees = np.zeros(_VOCAB, dtype=np.uint8)
        members = []
        for j, page in enumerate(pages):
            ids = np.unique(page) if page is not None else np.empty(0, dtype=np.uint32)
            masks[ids] |= 1 << j
            degrees[ids] += 1
            members.append(ids)
        weights = np.array([0] + [_UNIT * (_SLOTS-d) // d for d in range(1, _SLOTS+1)],
                           dtype=np.uint64)
        # The largest sum is 12,288 * 22 * 2**20, below 2**39.
        totals = [weights[degrees[ids]].sum(dtype=np.uint64) for ids in members]
        self._masks = _freeze(masks)
        self._weighted = _freeze(np.array(totals, dtype=np.uint64))
        self._flat = _freeze(np.array([len(ids) for ids in members], dtype=np.uint16))

    @property
    def nbytes(self):
        """Typed persistent payload, excluding object headers and transient arrays."""
        return self._masks.nbytes + self._weighted.nbytes + self._flat.nbytes

    def choose(self, prompt, mode="weighted"):
        """Return the unique positive maximum or None on ties and zero overlap."""
        _request(prompt, mode)
        flat = mode == "flat"
        overlap = [0] * _SLOTS
        # Gather one mask per distinct ID. Expand only qualifying bits.
        for mask in self._masks[np.unique(prompt)].tolist():
            if not mask:
                continue
            d = mask.bit_count()
            weight = 1 if flat else _UNIT * (_SLOTS-d) // d
            if not weight:
                continue
            while mask:
                bit = mask & -mask
                overlap[bit.bit_length()-1] += weight
                mask ^= bit

        norms = self._flat if flat else self._weighted
        # Python integers keep both the square and the cross products exact.
        winner = None
        best_num, best_den = 0, 1
        for j, common in enumerate(overlap):
            # Zero page mass implies zero overlap since all weights are nonnegative.
            if not common:
                continue
            numerator, denominator = common * common, int(norms[j])
            difference = numerator * best_den - best_num * denominator
            if difference > 0:
                winner = j
                best_num, best_den = numerator, denominator
            elif difference == 0:
                winner = None
        return winner


def scan(pages, prompt, mode="weighted"):
    """Independent direct set intersections and exact rational scores."""
    _pages(pages)
    _request(prompt, mode)
    query = set(prompt.tolist())
    sets = [set() if page is None else set(page.tolist()) for page in pages]
    counts = Counter(word for page in sets for word in page)
    values = {word: (1 if mode == "flat" else (23 * (1 << 20)) // n - (1 << 20))
              for word, n in counts.items()}
    scores = []
    for page in sets:
        mass = sum(values[w] for w in page)
        common = sum(values[w] for w in query.intersection(page))
        scores.append(Fraction(common**2, mass) if mass else Fraction(0))
    maximum = max(scores)
    return scores.index(maximum) if maximum > 0 and scores.count(maximum) == 1 else None

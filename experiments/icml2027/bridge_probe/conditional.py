"""Conditional two-page selection from two bounded raw-ID searches only."""

from typing import NamedTuple

import numpy as np

from .index import BUCKETS, CAPACITY, PAGE, PrefixIndex, _hash, _pairs

METHODS = ("lexical", "bridge", "protected", "permissive")


class Signals(NamedTuple):
    first: int
    corroborated: int
    anchor: int
    residual: int

    @property
    def chain(self):
        return min(self.anchor, self.residual)


class Choice(NamedTuple):
    lexical: tuple
    bridge: tuple
    protected: tuple
    permissive: tuple
    signals: Signals
    posting_slots: int
    count_reads: int
    staged_pages: int


def _keys(pages):
    raw = pages.astype(np.int64, copy=False)
    return np.concatenate((raw, BUCKETS + _hash(_pairs(raw))), axis=-1)


def _distinct(keys):
    return ~np.triu(keys[:, None] == keys, 1).any(-1)


def compare(query, candidates):
    """Raw equality only. Input order is lexical pair followed by bridge pair."""
    pairs = _pairs(np.vstack((query, candidates)))
    triples = (pairs[:, :-1] << 18) | (pairs[:, 1:] & (BUCKETS - 1))
    q, x, y, a, b = triples
    unique = _distinct(q)
    first = unique & (q[:, None] == x).any(-1)
    both = first & (q[:, None] == y).any(-1)
    anchor = unique & (q[:, None] == a).any(-1)
    nonquery = ~(pairs[3, :, None] == pairs[0]).any(-1)
    residual = _distinct(a) & nonquery[:-1] & nonquery[1:] & (a[:, None] == b).any(-1)
    return Signals(*(int(r.sum()) for r in (first, both, anchor, residual)))


def decide(lexical, bridge, signals):
    """The structured route identity check preserves the first selected page.

    Numeric IDs, token values, locations and task names never enter the comparison.
    """
    if min(*lexical, *bridge) < 0 or signals.chain <= signals.corroborated:
        return lexical, lexical
    if lexical[0] in bridge:
        alt = bridge[1] if lexical[0] == bridge[0] else bridge[0]
        pair = (lexical[0], alt)
        return pair, pair
    flexible = bridge if signals.chain > signals.first else lexical
    return lexical, flexible


class ConditionalIndex(PrefixIndex):
    """A second compact table shares the bridge's delayed insertion and ID archive."""

    def __init__(self):
        super().__init__(bucket_bits=20)
        self.terms = np.zeros((2 * BUCKETS, 2), dtype=np.uint16)

    @property
    def storage(self):
        return dict(**super().storage, lexical_bytes=self.terms.nbytes)

    def _insert(self, start, end):
        super()._insert(start, end)
        # One event per distinct (bucket, page). The raw query is held
        # outside both indices until the next append.
        page = np.arange(start, end, dtype=np.int64)
        events = np.unique(_keys(self.tokens[start:end]) * CAPACITY + page[:, None] + 1)
        keys = events // CAPACITY
        last = np.flatnonzero(np.r_[keys[1:] != keys[:-1], True])
        slot = keys[last]
        previous = (last > 0) & (keys[last - 1] == slot)
        second = np.where(previous, events[last - 1] % CAPACITY, self.terms[slot, 0])
        self.terms[slot, 1] = second
        self.terms[slot, 0] = events[last] % CAPACITY

    def _lexical(self, query):
        found = np.unique(self.terms[_keys(query)])
        ids = found[found > 0].astype(np.int64) - 1
        raw = self.tokens[ids]
        evidence = raw[:, :, None] == query
        unigram = evidence.any(1)
        bigram = (evidence[:, :-1, :-1] & evidence[:, 1:, 1:]).any(1)
        weights = PAGE + np.arange(PAGE)
        # Exactly the existing smooth boundary-weighted lexical control.
        scores = unigram @ (weights * _distinct(query))
        scores += bigram @ (2 * weights[1:] * _distinct(_pairs(query)))
        order = np.lexsort((-ids, -scores))
        candidates = list(map(int, ids[order[scores[order] > 0]][:2]))
        for i in range(self.size - 2, max(-1, self.size - 4), -1):
            if len(candidates) < 2 and i not in candidates:
                candidates.append(i)
        return tuple((candidates + [-1, -1])[:2]), len(ids)

    def compare_routes(self):
        """Return alternative decisions for an offline paired audit, before K/V reads."""
        if not self.size:
            raise ValueError("supply a complete prefix page")
        query = self.tokens[self.size - 1]
        direct, staged = self._lexical(query)
        route = super().select(policy="guarded")
        combined = direct + route.selected
        if min(combined) < 0:
            features = Signals(0, 0, 0, 0)
        else:
            features = compare(query, self.tokens[list(combined)])
            staged += 4
        strict, flex = decide(direct, route.selected, features)
        return Choice(
            direct,
            route.selected,
            strict,
            flex,
            features,
            62 + route.posting_ids,
            route.frequency_reads,
            staged + route.raw_candidate_pages,
        )

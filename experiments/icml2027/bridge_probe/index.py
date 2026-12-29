"""Two-stage lexical search with exactly one final sparse pair and no model dependencies."""

from typing import NamedTuple

import numpy as np


PAGE = 16
BUCKETS = 1 << 18
CAPACITY = 1 << 15
TILE = 1024
RESIDUAL_LIMIT = 16
MAX_NOMINATIONS = 62


def _pairs(tokens):
    x = tokens.astype(np.int64, copy=False)
    return (x[..., :-1] << 18) | x[..., 1:]


def _hash(pairs, bits=18):
    return (((pairs >> 18) * 1000003) ^ ((pairs & (BUCKETS - 1)) * 104729)) & ((1 << bits) - 1)


def _features(source, candidates, omit=None):
    """Exact distinct bigram overlap plus twice the distinct trigram overlap.

    With omit supplied, each contributing bigram must be absent from the
    visible page. A shared copy of the original query cannot earn bridge credit.
    """
    match = source[None, :, None] == candidates[:, None, :]
    if omit is not None:
        match &= ~np.isin(source, omit)[None, :, None]
    triads = (source[:-1] << 18) | (source[1:] & (BUCKETS - 1))
    pairs = np.unique(source, return_index=True)[1]
    triples = np.unique(triads, return_index=True)[1]
    coverage = match.any(2)
    a = coverage[:, pairs].sum(1)
    b = (match[:, :-1, :-1] & match[:, 1:, 1:]).any(2)[:, triples].sum(1)
    return a + 2 * b, coverage, b > 0


class Selection(NamedTuple):
    selected: tuple
    direct: tuple
    expanded: bool
    direct_candidates: tuple
    additional_candidates: tuple
    direct_strength: int
    chosen_strength: int
    posting_ids: int
    frequency_reads: int
    raw_candidate_pages: int
    bridge_anchors: int

    @property
    def proposed(self):
        return self.direct_candidates + self.additional_candidates


class PrefixIndex:
    """Rolling distinct page postings with bounded segment insertion scratch space.

    The most recent complete page is the query and is already read separately.
    Delay indexing that page until the next append to enforce exclusivity.
    """

    def __init__(self, *, depth=2, bucket_bits=18):
        if depth not in (2, 4):
            raise ValueError("two postings for bridge search or four for the direct control")
        if (
            type(bucket_bits) is not int
            or bucket_bits not in (18, 19, 20)
            or (depth == 4 and bucket_bits != 18)
        ):
            raise ValueError("bridge supports 18–20 bucket bits, the direct control uses 18")
        self.depth = depth
        self.bucket_bits = bucket_bits
        buckets = 1 << bucket_bits
        # Zero is padding. Positive uint16 values encode absolute IDs plus one.
        self.postings = np.zeros((buckets, depth), dtype=np.uint16)
        self.frequency = np.zeros(buckets, dtype=np.uint16)
        self.tokens = np.empty((CAPACITY, PAGE), dtype=np.int32)
        self.size = 0

    @property
    def storage(self):
        return dict(
            posting_bytes=self.postings.nbytes,
            frequency_bytes=self.frequency.nbytes,
            allocated_raw_bytes=self.tokens.nbytes,
            used_raw_bytes=self.size * PAGE * 4,
        )

    def extend(self, ids):
        x = np.asarray(ids)
        if (
            x.ndim != 1
            or x.size % PAGE
            or not np.issubdtype(x.dtype, np.integer)
            or self.size + x.size // PAGE > CAPACITY
            or (x < 0).any()
            or (x >= BUCKETS).any()
        ):
            raise ValueError(
                "append complete pages of 18-bit clean token IDs within 524288 positions"
            )
        old = self.size
        new = old + x.size // PAGE
        self.tokens[old:new] = x.reshape(-1, PAGE)
        for start in range(max(0, old - 1), new - 1, TILE):
            self._insert(start, min(start + TILE, new - 1))
        self.size = new
        return self

    def _insert(self, start, end):
        code = _hash(_pairs(self.tokens[start:end]), self.bucket_bits)
        page = np.arange(start, end, dtype=np.int64)
        # Each stage touches at most TILE * 15 records. Hash collisions and
        # repeated terms within a page yield a single posting in this bucket.
        events = np.unique(code * CAPACITY + page[:, None] + 1)
        key = events // CAPACITY
        last = np.flatnonzero(np.r_[key[1:] != key[:-1], True])
        count = np.diff(np.r_[-1, last])
        bucket = key[last]
        self.frequency[bucket] += count.astype(np.uint16)
        col = np.arange(self.depth)[None]
        prior = self.postings[bucket[:, None], np.maximum(col - count[:, None], 0)]
        current = events[np.maximum(last[:, None] - col, 0)] % CAPACITY
        self.postings[bucket] = np.where(col < count[:, None], current, prior)

    def _pages(self, codes):
        found = np.unique(self.postings[codes])
        return found[found > 0].astype(np.int64) - 1

    @staticmethod
    def _ordered(staged, scores):
        # Resolve score ties by raw content. No absolute position preference.
        order = [i for i, s in enumerate(scores) if s > 0]
        return sorted(order, key=lambda i: (-int(scores[i]), tuple(staged[i])))

    def _residual(self, query, anchors):
        """Probe shared features across the two anchors, ordered by selectivity."""
        if not len(anchors):
            return np.empty(0, dtype=np.int64), 0
        possible = np.unique(anchors)
        codes = np.unique(_hash(possible[~np.isin(possible, query)], self.bucket_bits))
        freq = self.frequency[codes]
        # A single-occurrence bucket contains only the originating page.
        useful = np.flatnonzero(freq >= 2)
        by_population = np.lexsort((codes[useful], freq[useful]))
        return codes[useful[by_population[:RESIDUAL_LIMIT]]], len(codes)

    def select(self, *, bridge=True, policy="score"):
        """One immutable prefix query. Return two page IDs for one final memory read."""
        if policy not in ("score", "protect", "trigram", "guarded"):
            raise ValueError("unknown bridge decision policy")
        if not bridge and policy != "score":
            raise ValueError("a bridge decision needs bridge mode")
        if bridge and self.depth != 2:
            raise ValueError("bridge mode keeps a strict 62-posting budget")
        if self.size == 0:
            raise ValueError("supply at least one complete query page")
        query = _pairs(self.tokens[self.size - 1])
        ids = self._pages(_hash(query, self.bucket_bits))
        staged = self.tokens[ids]
        grams = _pairs(staged)
        scores, coverage, _ = _features(query, grams)
        winners = self._ordered(staged, scores)[:2]
        selected = [int(ids[i]) for i in winners]
        initial = sum(int(scores[i]) for i in winners)
        # Use recency solely for otherwise empty slots, never as evidence.
        for i in range(self.size - 2, max(-1, self.size - 4), -1):
            if len(selected) < 2 and i not in selected:
                selected.append(i)
        direct = tuple((selected + [-1, -1])[:2])
        chosen = direct
        strength = initial
        probes = self.depth * len(query)
        extra = np.empty(0, dtype=np.int64)
        reads = 0
        # Same query evidence in two direct pages may indicate corroboration.
        # Both coverage vectors come only from the common visible query.
        protect = (
            policy in ("protect", "guarded")
            and len(winners) == 2
            and np.array_equal(coverage[winners[0]], coverage[winners[1]])
        )
        require_trigram = policy in ("trigram", "guarded")
        best_bridge = -1 if require_trigram else initial
        if bridge and winners and not protect:
            codes, reads = self._residual(query, grams[winners])
            probes += self.depth * len(codes)
            extra = np.setdiff1d(self._pages(codes), ids, assume_unique=True)
            pool = np.concatenate((ids, extra))
            more = self.tokens[extra]
            staged = np.concatenate((staged, more))
            features = np.concatenate((grams, _pairs(more)))
            for i in winners:
                # Rank both a direct interpretation and a bridge interpretation.
                # Reuse all staged raw candidate pages. No K/V reads happen here.
                residual, _, trigram = _features(grams[i], features, query)
                if require_trigram:
                    residual[~trigram] = 0
                residual[i] = 0
                order = self._ordered(staged, residual)
                if not order:
                    continue
                j = order[0]
                value = int(scores[i] + residual[j])
                if value > best_bridge:
                    best_bridge = value
                    chosen = (int(ids[i]), int(pool[j]))
                    strength = value
        return Selection(
            chosen,
            direct,
            chosen != direct,
            tuple(map(int, ids)),
            tuple(map(int, extra)),
            initial,
            strength,
            probes,
            reads,
            len(ids) + len(extra),
            len(winners) if bridge and not protect else 0,
        )

"""Matched direct posting layouts and rankers over a clean, page-aligned prefix.

Each cell charges one deployed route. The offline baseline check, audit counters
and the other cells' reads are separate from that route's work. Posting updates
count distinct (band, bucket, page) events, independent of slot depth.
"""

from typing import NamedTuple

import numpy as np

from bridge_probe import conditional as base
from bridge_probe.index import BUCKETS, CAPACITY, PAGE, TILE, PrefixIndex, _hash, _pairs


_WIDTH = 8
_WINDOWS = PAGE - _WIDTH + 1
_POWERS = np.array([pow(1_000_003, n, BUCKETS) for n in reversed(range(_WIDTH))], dtype=np.int64)


class Choice(NamedTuple):
    lexical: tuple
    protected: tuple
    bridge: tuple
    candidates: tuple
    postings: tuple
    work: dict


def _eight(pages):
    # Consecutive windows do not cross a page boundary. Reducing each power
    # before the dot product keeps the entire integer calculation below 2**39.
    windows = np.lib.stride_tricks.sliding_window_view(pages, _WIDTH, axis=-1)
    return (windows @ _POWERS) & (BUCKETS - 1)


def _post(table, codes, start):
    """Append one tile of events to a band of one or two newest distinct pages."""
    pages = np.arange(start + 1, start + 1 + len(codes), dtype=np.int64)
    packed = codes.astype(np.int64, copy=False) * CAPACITY + pages[:, None]
    events = np.unique(packed)
    keys, positions = np.divmod(events, CAPACITY)
    last = np.flatnonzero(np.r_[keys[1:] != keys[:-1], True])
    touched = keys[last]
    if table.shape[1] == 2:
        # If just one new page hit a bucket, retain the previous newest page.
        two = (last > 0) & (keys[last - 1] == touched)
        table[touched, 1] = np.where(two, positions[last - 1], table[touched, 0])
    table[touched, 0] = positions[last]
    return len(events)


def _insert_phrase(table, pages, start):
    # The first half has independent unigram and eightgram columns. The
    # second half has the original two bigram columns. No original table needed.
    u = _post(table[:BUCKETS, :1], pages, start)
    wide = _hash(_pairs(pages), 20)
    b = _post(table[BUCKETS:], wide & (BUCKETS - 1), start)
    e = _post(table[:BUCKETS, 1:], _eight(pages), start)
    # Count the original bridge's 20-bit bucket/page events in this same
    # tile without inspecting its entire frequency table at every query.
    wide.sort(axis=1)
    bridge = len(wide) + int(np.count_nonzero(wide[:, 1:] != wide[:, :-1]))
    return u + b, e, bridge


def _phrase_slots(table, query):
    return np.concatenate(
        (
            table[query, 0],
            table[BUCKETS + _hash(_pairs(query))].reshape(-1),
            table[_eight(query), 1],
        )
    )


def _rank(query, raw):
    equal = raw[:, :, None] == query
    words = equal.any(1)
    pairs = (equal[:, :-1, :-1] & equal[:, 1:, 1:]).any(1)
    weights = PAGE + np.arange(PAGE)
    scores = words @ (weights * base._distinct(query))
    scores += pairs @ (2 * weights[1:] * base._distinct(_pairs(query)))
    # Compare all nine starts with all nine starts on each raw candidate.
    # A hash hit alone has no rank bonus, including after a bucket collision.
    whole = equal[:, :_WINDOWS, :_WINDOWS].copy()
    for d in range(1, _WIDTH):
        whole &= equal[:, d : d + _WINDOWS, d : d + _WINDOWS]
    return scores, whole.any(axis=(1, 2))


def _pair(ids, scores, whole, size):
    keys = (-ids, -scores)
    order = np.lexsort(keys if whole is None else (*keys, ~whole))
    selected = list(map(int, ids[order[scores[order] > 0]][:2]))
    for page in (size - 2, size - 3):
        if len(selected) < 2 and page not in selected:
            selected.append(page)
    return tuple(selected)


def _cells(index, slots, updates, bridge, layout):
    query = index.tokens[index.size - 1]
    signed = slots.astype(np.int64) - 1
    ids = np.unique(signed[signed >= 0])
    postings = tuple(map(int, signed))
    candidates = tuple(map(int, ids))
    scores, whole = _rank(query, index.tokens[ids])
    storage = index.storage
    work = dict(
        lexical_bytes=index.terms.nbytes,
        bridge_bytes=storage["posting_bytes"] + storage["frequency_bytes"],
        allocated_raw_bytes=storage["allocated_raw_bytes"],
        used_raw_bytes=storage["used_raw_bytes"],
        posting_slots=len(slots) + bridge.posting_ids,
        count_reads=bridge.frequency_reads,
        staged_pages=len(ids) + bridge.raw_candidate_pages + 4,
        lexical_updates=updates[0],
        bridge_updates=updates[1],
    )
    out = {}
    for r, bonus in enumerate((None, whole)):
        lexical = _pair(ids, scores, bonus, index.size)
        pair = bridge.selected
        signals = base.compare(query, index.tokens[list(lexical + pair)])
        protected, _ = base.decide(lexical, pair, signals)
        out[f"{layout}R{r}"] = Choice(
            lexical,
            protected,
            pair,
            candidates,
            postings,
            dict(work, verification_pairs=r * len(ids) * _WINDOWS**2),
        )
    return out


class PhraseIndex(PrefixIndex):
    """Standalone P1 stream. extend delays insertion of the newest visible page."""

    def __init__(self):
        super().__init__(bucket_bits=20)
        self.terms = np.zeros((2 * BUCKETS, 2), dtype=np.uint16)
        self.lexical_updates = self.bridge_updates = 0

    @property
    def storage(self):
        return dict(**super().storage, lexical_bytes=self.terms.nbytes)

    def _insert(self, start, end):
        super()._insert(start, end)
        shared, phrase, bridge = _insert_phrase(self.terms, self.tokens[start:end], start)
        self.lexical_updates += shared + phrase
        self.bridge_updates += bridge

    def query(self):
        """Return the two P1 rankers on the same snapshot without writing any state."""
        if self.size < 3:
            raise ValueError("need two older pages and a visible page")
        slots = _phrase_slots(self.terms, self.tokens[self.size - 1])
        updates = self.lexical_updates, self.bridge_updates
        return _cells(self, slots, updates, self.select(policy="guarded"), "P1")


def choices(prefix, *, split=False):
    """Run both layouts offline. Exclude the newest page even on incremental appends."""
    if not (
        type(split) is bool
        and isinstance(prefix, np.ndarray)
        and prefix.dtype == np.int32
        and prefix.ndim == 1
        and 3 * PAGE <= prefix.size <= CAPACITY * PAGE
        and prefix.size % PAGE == 0
    ):
        raise ValueError("expected at least three aligned int32 pages and a boolean split")
    n = prefix.size // PAGE
    ends = (n // 2, n) if split else (n,)
    index = base.ConditionalIndex()
    for end in ends:
        index.extend(prefix[index.size * PAGE : end * PAGE])
    native = index.compare_routes()
    bridge = index.select(policy="guarded")
    query = index.tokens[n - 1]
    original = index.terms[base._keys(query)].reshape(-1)

    # Advanced indexing retained only the 62 P0 probe results. Reuse the
    # allocation, clearing every bucket before replaying P1 from the raw pages.
    # Both layouts insert the same distinct unigram and bigram events.
    index.terms.fill(0)
    common = extra = counters = old = 0
    for end in ends:
        for start in range(max(0, old - 1), end - 1, TILE):
            pages = index.tokens[start : min(start + TILE, end - 1)]
            shared, phrase, count = _insert_phrase(index.terms, pages, start)
            counters += count
            common += shared
            extra += phrase
        old = end
    result = _cells(index, original, (common, counters), bridge, "P0")
    control = result["P0R0"]
    if (
        control.lexical != native.lexical
        or control.bridge != native.bridge
        or control.protected != native.protected
        or any(
            control.work[k] != getattr(native, k)
            for k in ("posting_slots", "count_reads", "staged_pages")
        )
    ):
        raise ValueError("original protected search or query cost changed")
    slots = _phrase_slots(index.terms, query)
    result.update(_cells(index, slots, (common + extra, counters), bridge, "P1"))
    return result

"""Independent audit of the four direct routes on one supplied clean prefix.

The bridge pair comes from the frozen guarded search. This oracle verifies its
common identity and recomputes the strict protection decision from raw IDs.
It builds no persistent posting index and accepts no labels or layout metadata.
"""

from typing import NamedTuple

import numpy as np

_ARMS = ("P0R0", "P0R1", "P1R0", "P1R1")
_BUCKETS = 1 << 18
_MASK = _BUCKETS - 1
_BASE = 1_000_003
_TILE = 1024


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _grams(page, width):
    return {page[i : i + width] for i in range(17 - width)}


def _buckets(block, width):
    if width == 1:
        return block
    x = block.astype(np.int64)
    if width == 2:
        return ((x[:, :-1] * _BASE) ^ (x[:, 1:] * 104729)) & _MASK
    # Literal Horner steps, independent of the index's coefficient matrix.
    h = np.zeros((len(block), 9), dtype=np.int64)
    for j in range(8):
        h *= _BASE
        h += x[:, j : j + 9]
        h %= _BUCKETS
    return h


def _latest(history, keys, width, lookup):
    """Recover the latest distinct page numbers per bucket, in query order.

    Each matching event updates a maximum for its bucket. A second reduction
    skips every occurrence on that winning page. Visiting tiles from newest
    to oldest ensures a previous maximum never needs demotion.
    """
    unique = np.array(list(dict.fromkeys(keys)), dtype=np.intp)
    lookup[unique] = np.arange(1, len(unique) + 1, dtype=np.uint8)
    latest = np.full((len(unique) + 1, 2), -1, dtype=np.int32)
    for end in range(len(history), 0, -_TILE):
        start = max(0, end - _TILE)
        hits = lookup[_buckets(history[start:end], width)]
        positions = np.flatnonzero(hits)
        if not positions.size:
            continue
        slot = hits.ravel()[positions]
        page = start + positions // hits.shape[1]
        np.maximum.at(latest[:, 0], slot, page)
        if width != 8:
            older = page < latest[slot, 0]
            np.maximum.at(latest[:, 1], slot[older], page[older])
    result = latest[lookup[np.asarray(keys)]]
    lookup[unique] = 0
    return result


def _postings(pages, q):
    # Query hashes use Python integers and a sequential polynomial.
    pairs = [((a * _BASE) ^ (b * 104729)) & _MASK for a, b in zip(q[:-1], q[1:], strict=True)]
    phrases = []
    for i in range(9):
        h = 0
        for x in q[i : i + 8]:
            h = (h * _BASE + x) % _BUCKETS
        phrases.append(h)
    lookup = np.zeros(_BUCKETS, dtype=np.uint8)
    one = _latest(pages, q, 1, lookup)
    two = _latest(pages, pairs, 2, lookup).ravel().tolist()
    eight = _latest(pages, phrases, 8, lookup)[:, 0]
    original = one.ravel().tolist() + two
    phrase = one[:, 0].tolist() + two + eight.tolist()
    return tuple(original), tuple(phrase)


def _scores(q, raw):
    # Reassignment keeps the rightmost query position for repeated terms.
    single = {token: 16 + i for i, token in enumerate(q)}
    double = {q[i : i + 2]: 2 * (17 + i) for i in range(15)}
    phrases = _grams(q, 8)
    found = {}
    for index, page in raw.items():
        score = sum(single.get(t, 0) for t in set(page))
        score += sum(double.get(t, 0) for t in _grams(page, 2))
        intact = any(page[j : j + 8] in phrases for j in range(9))
        found[index] = score, intact
    return found


def _rank(candidates, scores, exact_first, n):
    ranked = sorted(
        ((exact_first and scores[i][1], scores[i][0], i) for i in candidates if scores[i][0] > 0),
        reverse=True,
    )
    chosen = [i for _, _, i in ranked[:2]]
    for i in (n - 1, n - 2):
        if len(chosen) < 2 and i not in chosen:
            chosen.append(i)
    return tuple(chosen)


class _Signals(NamedTuple):
    first: int
    corroborated: int
    anchor: int
    residual: int


def _signals(query, triples, direct, bridge):
    left, right = (triples[i] for i in direct)
    anchor, other = (triples[i] for i in bridge)
    visible = _grams(query, 3)
    first = visible & left
    blocked = _grams(query, 2)
    residual = sum(t[:2] not in blocked and t[1:] not in blocked for t in anchor & other)
    return _Signals(len(first), len(first & right), len(visible & anchor), residual)


def _decide(direct, bridge, signals):
    if (
        signals.anchor > signals.corroborated
        and signals.residual > signals.corroborated
        and direct[0] in bridge
    ):
        return direct[0], next(p for p in bridge if p != direct[0])
    return direct


def _indices(record, name):
    value = getattr(record, name, None)
    _require(
        type(value) is tuple
        and len(value) <= 62
        and all(type(i) is int or isinstance(i, np.integer) for i in value),
        "expected a tuple of integer page indices",
    )
    return value


def check(prefix, actual):
    """Raise ValueError on any disagreement. The last page is the visible query."""
    _require(
        type(prefix) is np.ndarray
        and prefix.ndim == 1
        and prefix.dtype == np.dtype("int32")
        and 48 <= prefix.size <= 524288
        and prefix.size % 16 == 0
        and prefix.min() >= 0
        and prefix.max() < _BUCKETS,
        "expected complete int32 pages of clean 18-bit IDs",
    )
    _require(type(actual) is dict and tuple(actual) == _ARMS, "wrong route inventory or order")
    pages = prefix.reshape(-1, 16)
    q = tuple(pages[-1].tolist())
    history = pages[:-1]
    n = len(history)
    bridge = _indices(actual[_ARMS[0]], "bridge")
    _require(
        len(bridge) == 2 and bridge[0] != bridge[1] and 0 <= min(bridge) and max(bridge) < n,
        "invalid historical bridge pair",
    )
    postings = _postings(history, q)
    candidates = [tuple(sorted(set(slots) - {-1})) for slots in postings]
    raw = {i: tuple(history[i].tolist()) for i in set().union(*candidates)}
    scores = _scores(q, raw)
    # Recency and the trusted bridge may add pages outside the direct pool.
    for i in (*bridge, n - 1, n - 2):
        if i not in raw:
            raw[i] = tuple(history[i].tolist())
    triples = {i: _grams(page, 3) for i, page in raw.items()}
    protections = {}
    for k, arm in enumerate(_ARMS):
        record = actual[arm]
        layout, exact_first = divmod(k, 2)
        _require(_indices(record, "bridge") == bridge, "bridge changed across arms")
        _require(_indices(record, "postings") == postings[layout], "direct posting mismatch")
        pool = candidates[layout]
        _require(_indices(record, "candidates") == pool, "wrong direct nominations")
        direct = _rank(pool, scores, bool(exact_first), n)
        _require(_indices(record, "lexical") == direct, "lexical ranking mismatch")
        if direct not in protections:
            features = _signals(q, triples, direct, bridge)
            protections[direct] = _decide(direct, bridge, features)
        _require(_indices(record, "protected") == protections[direct], "protection mismatch")

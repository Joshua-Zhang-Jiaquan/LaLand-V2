"""Independent NumPy oracle for the two historical pages of one committed prefix.

Reconstruct only the requested posting tails by scanning the prefix. This is a
numerical reference, not a measurement of the indexed implementation's cost.
"""

import numpy as np

_PAGE = 16
_BUCKETS = 1 << 18


def _pairs(left, right):
    return _BUCKETS + (((left * 1000003) ^ (right * 104729)) & (_BUCKETS - 1))


def _postings(events, keys, depth):
    """Repeated events and hash collisions on a page consume just one rank."""
    for key in keys:
        hits = np.flatnonzero((events == key).any(axis=1))
        yield from hits[-depth:].tolist()


def _grams(row, n):
    return list(zip(*(row[i:] for i in range(n))))


def _rank(history, buckets, query):
    # One unigram predecessor and two adjacent-pair predecessors per position.
    candidates = set(_postings(history, query, 1))
    pairs = _grams(query, 2)
    candidates.update(_postings(buckets, (_pairs(a, b) for a, b in pairs), 2))

    # Writing in chronological order keeps the weight of the final occurrence.
    unit = {token: 16 + i for i, token in enumerate(query)}
    pair = {key: 2 * (17 + i) for i, key in enumerate(pairs)}
    scores = []
    for p in candidates:
        row = history[p].tolist()
        score = sum(unit.get(key, 0) for key in set(row))
        score += sum(pair.get(key, 0) for key in set(_grams(row, 2)))
        if score:
            scores.append((score, p))
    ranked = [p for _, p in sorted(scores, reverse=True)]
    newest = len(history) - 1
    first = ranked[0] if ranked else newest
    fallback = newest - 1 if first == newest else newest
    return first, ranked[1] if len(ranked) >= 2 else fallback


def _route(pages, second_hop):
    rows = np.asarray(pages)
    if rows.ndim != 2 or rows.shape[1] != _PAGE or len(rows) > 1 << 15:
        raise ValueError("expected up to 32768 complete 16-token pages")
    if rows.dtype.kind not in "iu" or (rows < 0).any() or (rows >= _BUCKETS).any():
        raise ValueError("expected clean 18-bit integer token IDs")
    if len(rows) < 2:
        return -1, -1
    history = rows[:-1].astype(np.int64, copy=False)
    buckets = _pairs(history[:, :-1], history[:, 1:])
    query = rows[-1].tolist()
    a, b = _rank(history, buckets, query)
    if not second_hop or b < 0:
        return a, b

    primary = history[a].tolist()
    excluded = set(_grams(query, 2))
    probes = [pair for pair in _grams(primary, 2) if pair not in excluded][-8:]
    # A and B still consume posting ranks. Remove them only after the lookup.
    candidates = set(_postings(buckets, (_pairs(*p) for p in probes), 2)) - {a, b}
    visible = set(_grams(query, 3))
    first = set(_grams(primary, 3))
    f = len(visible & first)
    s = len(visible.intersection(_grams(history[b].tolist(), 3)))
    eligible = {t for t in first if t[:2] not in excluded and t[1:] not in excluded}
    r, c = max(
        ((len(eligible.intersection(_grams(history[p].tolist(), 3))), p) for p in candidates),
        default=(0, -1),
    )
    strength = min(f, r)
    return a, c if strength >= 2 and strength > s else b


def direct(pages):
    """Rank the 46 direct posting slots, using recency to fill missing matches."""
    return _route(pages, False)


def select(pages):
    """Keep the primary page and optionally replace the secondary via 16 more slots."""
    return _route(pages, True)

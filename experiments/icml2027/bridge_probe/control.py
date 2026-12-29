"""Reference one-hop lexical policy. Offline posting construction, fixed probe count."""

import numpy as np

from .index import CAPACITY, _hash, _pairs


def lexical(prefix):
    """Return the two recency-weighted matches from all visible unigrams and pairs."""
    pages = prefix.reshape(-1, 16).astype(np.int64, copy=False)
    n = len(pages) - 1
    codes = (_pairs(pages), pages)
    selected = set()
    # The visible recent page is unavailable for nomination. Rebuild prior
    # last-two postings per key in this reference, outside measured search.
    for buckets in (pages, _hash(codes[0])):
        events = np.unique(buckets[:-1] * CAPACITY + np.arange(n)[:, None])
        if not len(events):
            continue
        q = buckets[-1]
        idx = np.searchsorted(events, (q + 1) * CAPACITY)[:, None] - np.arange(1, 3)
        hits = events[idx.clip(min=0)]
        selected.update(map(int, hits[(idx >= 0) & (hits // CAPACITY == q[:, None])] % CAPACITY))

    def score(j):
        total = 0
        for vals, first, weight in ((codes[0], 17, 2), (pages, 16, 1)):
            match = set(vals[j])
            latest = {v: (i + first) * weight for i, v in enumerate(vals[-1]) if v in match}
            total += sum(latest.values())
        return total, j

    ordered = sorted((p for p in selected if score(p)[0]), key=score, reverse=True)
    for p in range(n - 1, max(-1, n - 3), -1):
        if len(ordered) < 2 and p not in ordered:
            ordered.append(p)
    return tuple((ordered + [-1, -1])[:2])

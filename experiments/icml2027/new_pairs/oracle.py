"""Independent scans and likelihood checks on already accepted observations."""

from collections import Counter
from math import log

import numpy as np

from interrupted.product import product
from short_report_262 import require

from .state import LEVELS


class Scan:
    """Private audit copy. No storage or result from this object enters a forecast."""

    def __init__(self, pages):
        self.pages = np.stack(pages)
        presence = np.stack([np.bincount(page, minlength=248070) > 0 for page in pages])
        self.only = np.where(presence.sum(axis=0) == 1, presence.argmax(axis=0), -1)
        self.m = len(pages)
        self.sizes = tuple(np.bincount(self.only[self.only >= 0], minlength=self.m).tolist())

    def verify(self, context, token, read, record):
        """Scan for the preceding ID, then extend every occurrence independently."""
        page = self.pages
        rows, ends = np.nonzero(page[:, :-1] == context[-1])
        ends += 1
        next_ids = np.unique(page[rows, ends])
        repeated = bool((next_ids == token).any())
        seen = self.only[next_ids]
        excluded = tuple(np.bincount(seen[seen >= 0], minlength=self.m).tolist())
        j = int(self.only[token])
        owner = j if j >= 0 and not repeated else None
        require(record.owner == owner and read.view.sizes == self.sizes
                and read.view.excluded == excluded, "wrong vocabulary support")
        if repeated:
            require(record.state >= record.base-1.e-12, "credit on a continued bigram")

        # Extend from the newest ID, unlike the lexicographic four-ID search.
        length, postings, scanned = 0, (), 0
        for k in range(2, 17):
            if not rows.size:
                break
            keep = (ends >= k) & (page[rows, np.maximum(0, ends-k)] == context[-k])
            rows, ends = rows[keep], ends[keep]
            if k == 4:
                scanned = len(rows)
            if k in LEVELS and len(rows):
                length = k
                postings = tuple(sorted(Counter(page[rows, ends].tolist()).items()))
        require((length, postings, scanned) == (read.length, read.counts, read.scanned),
                "wrong pooled successors")
        return repeated


def proof(records, lengths):
    """Check likelihoods of the three copy gates and the posterior over pages."""
    require(len(records) == len(lengths) == 256, "incomplete suffix")
    parts = np.array([r.components for r in records])
    base = parts[:, 0]
    state = np.array([r.state for r in records])
    checks = [product(parts, state, "posterior")]
    if records[0].pooled is not None:
        checks.append(product(parts, np.array([r.pooled for r in records]), "pooled"))
        disabled = parts.copy()
        disabled[:, 1] = base
        checks.append(product(disabled, np.array([r.disabled for r in records]), "posterior"))
    drift = 0.
    for k in LEVELS:
        idx = np.flatnonzero(np.array(lengths) == k)
        if not len(idx):
            continue
        costs = np.array([records[i].gates for i in idx])
        target = log(4.)-np.logaddexp.reduce(-costs.cumsum(axis=0), axis=1)
        drift = max(drift, float(abs(base[idx].cumsum()-target).max()))
    excess = float((state-base).cumsum().max())
    require(drift <= 2.e-9 and excess <= log(2.)+2.e-9, "copy or state proof failed")
    return [*np.max(checks, axis=0).tolist(), drift, max(excess, 0.)]

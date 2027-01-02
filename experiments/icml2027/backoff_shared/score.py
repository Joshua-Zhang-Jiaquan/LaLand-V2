"""Causal postings shared across readers. Every reader maintains independent weights."""
from collections import Counter
from math import log

import numpy as np

from backoff_state import EMPTY, State, empirical, lookup, reference
from copy_path import State as Tracker, reference as check_track
from suffix_cache import engine, oracle

from . import TOL, require


def postings(ids):
    """Run before appending each accepted ID. Return lists, never labels, to the predictors."""
    require(type(ids) is np.ndarray and ids.shape == (4096,) and ids.dtype.kind in "iu"
            and 0 <= ids.min() and ids.max() < 248044, "invalid shared history")
    exact = engine.collect(ids)
    index = lookup.Index(ids[:3840].astype("<u4"))
    short = []
    for i, row in enumerate(exact, 3840):
        require(row == oracle._scan(ids[:i]) and index.position == i, "wrong exact postings")
        group = EMPTY if row else index.lookup()
        if not row:
            require(group == lookup.scan(ids[:i]), "wrong short postings")
        short.append(group)
        index.append(int(ids[i]))
    return exact, short


def activity(y, exact, short):
    """Logical work for one traversal, independent of all model scores."""
    items = Counter()
    for target, row, group in zip(y, exact, short, strict=True):
        winners = engine.winners(row)
        items["four_votes"] += len(row)
        items["four_kept"] += len(winners)
        items["four_active"] += int(bool(row))
        items["four_correct"] += int(any(t == target for p, t, k in winners))
        items["covered"] += int(any(t == target for part in group for p, t in part))
        for j, part in enumerate(group, 1):
            items[f"votes_{j}"] += len(part)
            items[f"active_{j}"] += int(bool(part))
            items[f"correct_{j}"] += int(any(t == target for p, t in part))
    return items


def work(counts):
    misses = 4096-counts["four_active"]
    return dict(counts, four_queries=4096, short_queries=3*misses, misses=misses,
                four_entries=16*(4096-4), short_entries=16*sum(4096-j for j in (1, 2, 3)),
                short_votes=sum(counts[f"votes_{j}"] for j in (1, 2, 3)))


def forecast(states, exact, short, position):
    tracker, fixed, adaptive = states
    require(position == 3840 + fixed.step == 3840 + adaptive.step, "shifted forecast")
    # backoff_state checks the outer 524K limit. Enforce the actual 4K cursor as well.
    empirical(short, position)
    return tracker.predict(exact, position), fixed.predict(exact, short), adaptive.predict(exact, short)


def reset():
    return Tracker(), State("fixed"), State()


def score(native, y, exact, short):
    """One reader, one text. Reuse the old online scores and independently audit both layers."""
    online = engine.score(native, y, exact)[0][2]
    require(online.min() >= 0, "negative online NLL")
    result = np.empty((5, 256), dtype=np.float64)
    result[0], result[1] = native, online
    states = reset()
    for k, (row, group) in enumerate(zip(exact, short, strict=True)):
        first, fixed, adaptive = forecast(states, row, group, 3840+k)
        b, tracker = first.observe(y[k], float(online[k]))
        f, u = fixed.observe(y[k], b)
        a, v = adaptive.observe(y[k], b)
        require((not row or f == a == b) and (row or b == online[k])
                and (any(group) or f == a == b), "changed gate or abstention")
        result[2:, k] = b, f, a
        states = tracker, u, v
    base = result[2]
    adaptive, fixed = reference.losses(base, y, short)
    expected = np.array([oracle._losses(native, exact, y)[2],
                         check_track.losses(y, online, exact, "keyed"), fixed, adaptive])
    error = float(np.abs(result[1:] - expected).max())
    require(error < TOL and np.max(np.cumsum(base-online)) <= log(2)+TOL
            and np.max(np.cumsum(result[4]-base)) <= log(2)+TOL, "prefix or likelihood error")
    return result, error

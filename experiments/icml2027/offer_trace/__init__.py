"""Three causal copy allocations on the same frozen native distribution."""

from hashlib import sha256
from math import isfinite

import numpy as np

from backoff_state import EMPTY, TARGETS, lookup, token
from calibrated_cache import State as Calibrated
from context_copy import WIDTHS, _winner
from copy_path import require
from offered_copy import State
from suffix_cache.index import Index

READERS = ("original", "counts", "expected")


def _field(trace, name, shape, dtype):
    a = trace.get(name)
    require(isinstance(a, np.ndarray) and a.shape == shape
            and (a.dtype.kind in "iu" if dtype == "id" else a.dtype == dtype),
            f"bad trace field {name}")
    return a


def _indexes(x, widths=WIDTHS):
    require(isinstance(x, np.ndarray) and x.ndim == 1 and x.dtype.kind in "iu"
            and len(x) in widths, "invalid history")
    prefix = x[:-TARGETS]
    exact = Index(len(x))
    for v in prefix:
        exact.append(token(int(v)))
    return exact, lookup.Index(prefix.astype("<u4", copy=False))


def _lookup(exact, short, pos):
    require(exact.position == short.position == pos, "shifted lookup")
    row = exact.lookup()
    return row, EMPTY if row else short.lookup()


def _finish(ids, trace):
    require(str(trace.get("fingerprint")) == sha256(np.ascontiguousarray(ids, dtype="<u4")).hexdigest(),
            "different native history")


def evaluate(x, trace):
    """Score original, counts-only and expected-count allocation on the same 4K or 16K crop."""
    exact, short = _indexes(x)
    start = len(x) - TARGETS
    first = trace.get("first")
    require(isinstance(first, np.ndarray) and first.ndim == 1 and first.dtype.kind in "iu"
            and 0 < len(first) < len(x), "invalid first occurrences")
    words = _field(trace, "words", first.shape, "id")
    table = _field(trace, "dictionary", (TARGETS, len(words)), np.float32)
    known, pred, y = (_field(trace, k, (TARGETS,), "id") for k in ("nknown", "pred", "y"))
    high, target = (_field(trace, k, (TARGETS,), np.float64) for k in ("high", "target"))
    columns = {}

    def accept(pos, v):
        if v not in columns:
            j = len(columns)
            require(j < len(words) and int(first[j]) == pos and int(words[j]) == v,
                    "different first occurrence")
            columns[v] = j

    for i in range(start):
        accept(i, int(x[i]))
    loss = {k: np.empty(TARGETS, np.float64) for k in READERS}
    hit = {k: np.empty(TARGETS, np.bool_) for k in READERS}
    counts = dict(exact=0, short=0, empty=0, multi=0, with_history=0, eligible=0,
                  native_accesses=0, max_offers=0)
    for name in ("changed", "loss_changed", "top_changed", "ambiguous"):
        counts[name] = dict.fromkeys(READERS, 0)
    state = State()
    for i in range(TARGETS):
        pos = start + i
        require(int(known[i]) == len(columns), "shifted dictionary")
        row, group = _lookup(exact, short, pos)
        counts["exact" if row else "short" if any(group) else "empty"] += 1
        top, peak = token(int(pred[i])), float(high[i])
        require(isfinite(peak) and peak <= 0, "invalid native maximum")
        visible = {}

        def logp(v):
            require(v in columns, "unseen offer")
            col = columns[v]
            if col not in visible:
                q = table[i, col]
                require(isfinite(q) and q <= np.float32(peak), "invalid native score")
                visible[col] = q
            return visible[col]

        if top in columns:
            require(logp(top) == np.float32(peak), "inconsistent native maximum")
        forecast = state.predict(row, group, pos, lambda v: -float(logp(v)))
        offers = forecast.offers
        multi = len(offers) >= 2
        counts["native_accesses"] += len(offers)
        counts["max_offers"] = max(counts["max_offers"], len(offers))
        counts["multi"] += int(multi)
        counts["with_history"] += int(multi and any(e.word in offers for e in state.entries))
        winners = {}
        for k in READERS:
            dist = getattr(forecast, k)
            winners[k], ambiguous = _winner(dist, top, peak, visible, columns)
            counts["ambiguous"][k] += int(ambiguous)
            counts["changed"][k] += int(dist != forecast.original)
            counts["top_changed"][k] += int(winners[k] != winners["original"])

        # All three decisions precede the first read of this observed ID or its loss.
        v, lp = token(int(x[pos])), float(target[i])
        require(v == int(y[i]) and isfinite(lp) and lp <= peak and (v != top or lp == peak),
                "invalid native target")
        if v in columns:
            require(logp(v) == np.float32(lp), "inconsistent target score")
        observed, state = forecast.observe(v, -lp)
        counts["eligible"] += int(multi and v in offers)
        for k in READERS:
            loss[k][i] = getattr(observed, k)
            hit[k][i] = winners[k] == v
            counts["loss_changed"][k] += int(loss[k][i] != observed.original)
        exact.append(v)
        short.append(v)
        if i + 1 < TARGETS:
            accept(pos, v)

    require(len(columns) == len(words), "extra columns")
    _finish(x, trace)
    return loss, hit, counts


def cross_history(full_ids, short_trace):
    """Calibrated NLL only, using 16K lookup and native target scores from the aligned last 4K."""
    exact, short = _indexes(full_ids, (16384,))
    y = _field(short_trace, "y", (TARGETS,), "id")
    target = _field(short_trace, "target", (TARGETS,), np.float64)
    result = np.empty(TARGETS, np.float64)
    state = Calibrated()
    for i in range(TARGETS):
        pos = len(full_ids) - TARGETS + i
        row, group = _lookup(exact, short, pos)
        forecast = state.predict(row, group, pos)
        v, lp = token(int(full_ids[pos])), float(target[i])
        require(v == int(y[i]) and isfinite(lp) and lp <= 0, "invalid short target")
        result[i], state = forecast.observe(v, -lp)
        exact.append(v)
        short.append(v)
    _finish(full_ids[-4096:], short_trace)
    return result

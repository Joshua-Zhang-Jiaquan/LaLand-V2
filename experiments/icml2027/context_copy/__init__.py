"""Score a calibrated continuation index against a frozen, pointer-inclusive trace."""

from hashlib import sha256
from math import isfinite

import numpy as np

from backoff_state import EMPTY, TARGETS, lookup, token
from calibrated_cache import State
from copy_path import require
from suffix_cache.index import Index

WIDTHS = (4096, 16384)


def _winner(forecast, native, high, row, columns):
    """Only boosted IDs can beat the native winner. Lower ID breaks adjusted ties."""
    loss = forecast.loss(native, -high)
    scores = {native: (loss, loss, loss)}
    for y, mass in forecast.atoms:
        if y == native or not mass:
            continue
        require(y in columns, "candidate outside accepted prefix")
        stored = row[columns[y]]
        require(isfinite(stored) and stored <= np.float32(high), "invalid atom log probability")

        # The trace stores seen-word log probabilities in FP32. Bound a rounded
        # log probability by the midpoints to its neighbors and the native max.
        q = float(stored)
        with np.errstate(under="ignore"):
            lo = (q + float(np.nextafter(stored, np.float32(-np.inf)))) / 2
            hi = (q + float(np.nextafter(stored, np.float32(np.inf)))) / 2
        scores[y] = tuple(forecast.loss(y, -min(v, high)) for v in (q, hi, lo))

    winner = min(scores, key=lambda y: (scores[y][0], y))
    overlap = any(v[1] <= scores[winner][2] for y, v in scores.items() if y != winner)
    return winner, overlap


def evaluate_with_counts(x, r, *, history=None):
    """Return per-token loss and hit vectors plus aggregate lookup and precision counts."""
    require(isinstance(x, np.ndarray) and x.ndim == 1 and x.dtype.kind in "iu"
            and len(x) in WIDTHS, "expected a 4K or 16K integer sequence")
    if history is None:
        history = len(x)
    require(type(history) is int and history in WIDTHS and history <= len(x), "invalid crop")

    def field(key, shape, kind):
        a = r[key]
        require(isinstance(a, np.ndarray) and a.shape == shape
                and (a.dtype.kind in "iu" if kind == "id" else a.dtype == kind),
                f"bad trace field {key}")
        return a

    first = r["first"]
    require(isinstance(first, np.ndarray) and first.ndim == 1 and first.dtype.kind in "iu"
            and 0 < len(first) < len(x), "invalid first occurrences")
    words = field("words", first.shape, "id")
    table = field("dictionary", (TARGETS, len(first)), np.float32)
    known, pred, labels = (field(k, (TARGETS,), "id") for k in ("nknown", "pred", "y"))
    high, target = (field(k, (TARGETS,), np.float64) for k in ("high", "target"))
    columns = {}

    def accept(pos, y):
        # The dictionary uses the full native prefix, even for a cropped lookup.
        if y not in columns:
            col = len(columns)
            require(col < len(words) and int(words[col]) == y and int(first[col]) == pos,
                    "different first occurrence")
            columns[y] = col

    start = len(x) - TARGETS
    left = len(x) - history
    exact = Index(history)
    for i in range(start):
        v = token(int(x[i]))
        accept(i, v)
        if i >= left:
            exact.append(v)
    short = lookup.Index(x[left:start].astype("<u4", copy=False))
    state = State()
    nll, hit = np.empty(TARGETS, np.float64), np.empty(TARGETS, np.bool_)
    counts = dict(exact=0, short=0, empty=0, ambiguous=0)
    for i in range(TARGETS):
        pos = start + i
        require(int(known[i]) == len(columns) and exact.position == short.position == pos - left,
                "shifted prefix")
        row = exact.lookup()
        f = state.predict(row, EMPTY if row else short.lookup(), exact.position)
        counts[("exact", "short")[f.gate] if f.gate is not None else "empty"] += 1
        top = token(int(pred[i]))
        peak = float(high[i])
        require(isfinite(peak) and peak <= 0, "invalid native maximum")
        if top in columns:
            require(table[i, columns[top]] == np.float32(peak), "different native maximum")
        winner, overlap = _winner(f, top, peak, table[i], columns)
        counts["ambiguous"] += int(overlap)

        # Only now inspect this position's target and update the streaming state.
        y = token(int(x[pos]))
        lp = float(target[i])
        require(y == int(labels[i]) and isfinite(lp) and lp <= peak and (y != top or lp == peak),
                "invalid target")
        if y in columns:
            require(table[i, columns[y]] == np.float32(lp), "different target probability")
        hit[i] = winner == y
        nll[i], state = f.observe(y, -lp)
        exact.append(y)
        short.append(y)
        if i + 1 < TARGETS:
            accept(pos, y)

    require(len(columns) == len(words)
            and str(r["fingerprint"]) == sha256(np.ascontiguousarray(x, dtype="<u4")).hexdigest(),
            "different sequence")
    return nll, hit, counts


def evaluate(x, r, *, history=None):
    """Score 256 teacher-forced targets. Optionally crop only the lookup to 4K."""
    return evaluate_with_counts(x, r, history=history)[:2]

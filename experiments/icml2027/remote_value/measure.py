"""Observe verified lists without changing their lookup inputs, state or future history."""

from collections import Counter
from math import exp, fsum, log, log1p
from typing import NamedTuple

import numpy as np

from backoff_state import token
from calibrated_cache import State
from short_report_262 import require

from . import CONFOUNDS, LEVELS, START, TOL, WORK

# One row per target. No raw word, position or posting is retained.
EVENT = np.dtype([("gate", "i1"), *((name, "u1") for name in (*WORK, *CONFOUNDS))])


class Trace(NamedTuple):
    loss: np.ndarray
    support: np.ndarray
    events: np.ndarray
    audit: float


def rotate(opening, row, group):
    """Substitute visible values after the lookup. Crossing positions stay intact."""
    cut = len(opening)
    require(cut > 0 and cut % 2 == 0, "expected a nonempty even opening")

    def value(p, y):
        if p >= cut:
            return y
        require(0 <= p and int(opening[p]) == y, "wrong remote posting value")
        return token(int(opening[(p + cut // 2) % cut]))

    return (
        tuple((p, value(p, y), k) for p, y, k in row),
        tuple(tuple((p, value(p, y)) for p, y in part) for part in group),
    )


def _choices(row, group):
    """The exact gate keeps its longest ties. A short list retains multiplicity."""
    if not row:
        return [part for part in group if part]
    longest = max(k for _, _, k in row)
    return [tuple((p, y) for p, y, k in row if k == longest)]


def _work(row, group, other, changed, cut):
    """Count retrieved values before and after winner filtering on one prediction."""
    first = _choices(row, group)
    second = _choices(other, changed)
    original = [(p, y) for part in first for p, y in part]
    moved = [(p, y) for part in second for p, y in part]

    def tally(left, right):
        remote = different = 0
        for (p, y), (q, z) in zip(left, right, strict=True):
            require(p == q and (p < cut or y == z), "changed posting or local value")
            remote += p < cut
            different += y != z
        return remote, different

    selected, different = tally(original, moved)
    remote, changed_all = selected, different
    distinct = []
    if row:
        require([k for _, _, k in row] == [k for _, _, k in other], "changed extension")
        remote, changed_all = tally([(p, y) for p, y, _ in row], [(p, y) for p, y, _ in other])
    else:
        for a, b in zip(first, second, strict=True):
            distinct.append(len({y for _, y in a}) != len({y for _, y in b}))
    # The first nonempty list uses its empirical histogram directly. Only
    # subsequent lists have a weight that depends on the distinct count.
    return dict(
        active=int(bool(first)),
        votes=len(row) if row else len(original),
        selected=len(original),
        remote=remote,
        changed_remote=changed_all,
        selected_remote=selected,
        changed_selected=different,
        eligible=int(selected > 0),
        distinct=int(any(distinct)),
        weight=int(any(distinct[1:])),
    )


def _reference(state, row, group, forecast, y, nll):
    """Recompute mass from integer counts and the same pre-observation log weights."""
    hist = {}
    for part in _choices(row, group):
        counts = Counter(code for _, code in part)
        n, d = len(part), len(counts)
        if hist:
            hist = {
                c: (counts[c] + d * hist.get(c, 0.0)) / (n + d) for c in counts.keys() | hist.keys()
            }
        else:
            hist = {c: m / n for c, m in counts.items()}
    rate = 0.0
    if hist:
        weights = list(map(exp, state.exact if row else state.short))
        rate = fsum(x * w for x, w in zip((0, 1, 16, 30), weights, strict=True)) / (
            32 * fsum(weights)
        )
    actual = dict(forecast.atoms)
    require(set(actual) == set(hist), "sparse support drift")
    error = abs(forecast.base - (1 - rate))
    for c, mass in hist.items():
        error = max(error, abs(actual[c] - rate * mass))
    base_log = log1p(-rate) - nll
    extra = rate * hist.get(y, 0.0)
    expected = -float(np.logaddexp(base_log, log(extra))) if extra else -base_log
    return max(error, abs(expected - forecast.loss(y, nll)))


def forecasts(state, opening, row, group, position):
    """Create all four same-state forecasts prior to reading any label or neural loss."""
    require(len(opening) <= position, "opening is not yet closed")
    intact = state.predict(row, group, position)
    other, changed = rotate(opening, row, group)
    exact = state.predict(other, group, position)
    short = state.predict(row, changed, position)
    both = state.predict(other, changed, position)
    paths = intact, exact, short, both
    require(
        all(f.prior is state and f.gate == intact.gate and f.base == intact.base for f in paths),
        "changed gate, state or neural coefficient",
    )
    require(
        (short == intact and both == exact) if row else (exact == intact and both == short),
        "interaction on an exclusive gate",
    )
    counts = _work(row, group, other, changed, len(opening))
    counts["gate"] = -1 if intact.gate is None else intact.gate
    counts["changed"] = int(intact.atoms != both.atoms)
    require(not counts["changed"] or counts["changed_selected"], "unexplained mass change")
    return paths, counts, (other, changed)


def episode(opening, observed, native, rows, groups, parent_loss, parent_support, *, start=START):
    """One verified document. Parent arrays are ordered intact then recent."""
    n = len(observed)
    require(
        0 < n <= 256
        and parent_loss.shape == parent_support.shape == (2, n)
        and parent_loss.dtype == np.float64
        and parent_support.dtype == np.bool_
        and np.isfinite(parent_loss).all()
        and parent_loss.min() >= 0,
        "invalid source trace",
    )
    loss = np.empty((len(LEVELS), n), dtype=np.float64)
    support = np.empty(loss.shape, dtype=bool)
    loss[-1] = parent_loss[1]
    support[-1] = parent_support[1]
    events = np.zeros(n, dtype=EVENT)
    state, error = State(), 0.0
    require(len(rows) == len(groups) == len(native) == n, "incomplete lookup trajectory")
    for j, (row, group) in enumerate(zip(rows, groups, strict=True)):
        paths, counts, rotated = forecasts(state, opening, row, group, start + j)
        intact, _, _, both = paths
        y, nll = token(observed[j]), float(native[j])
        error = max(
            error,
            _reference(state, row, group, intact, y, nll),
            _reference(state, *rotated, both, y, nll),
        )
        for i, forecast in enumerate(paths):
            loss[i, j] = forecast.loss(y, nll)
            support[i, j] = y in dict(forecast.atoms)
        counts["affected"] = int(loss[0, j] != loss[3, j])
        require(counts["changed"] or not counts["affected"], "loss changed with identical atoms")
        for name, value in counts.items():
            events[name][j] = value
        value, state = intact.observe(y, nll)
        require(value == loss[0, j] and state.step == j + 1, "intact update drift")

    require(
        error <= TOL
        and np.array_equal(loss[0], parent_loss[0])
        and np.array_equal(support[0], parent_support[0]),
        "calibrated replay drift",
    )
    return Trace(loss, support, events, error)

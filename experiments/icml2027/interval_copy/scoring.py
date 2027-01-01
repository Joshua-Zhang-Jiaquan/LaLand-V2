"""One observed posting list feeds each online prediction before the target is revealed."""

from math import exp, fsum
import numpy as np

from interval_reference import reference
from suffix_cache.engine import check
from . import RULES, State

FIELDS = ("buffer", *RULES, "active", "hit")


def episode(ids, base, rows, cut):
    check(base.shape == (256,) and base.dtype == np.float64 and len(rows) == 256, "episode size")
    states = [State(rule=k) for k in RULES]
    trace = {"odds": [states[0].odds], **{k: [] for k in FIELDS}}
    for i, row in enumerate(rows):
        forecasts = [v.predict(row, cut) for v in states]
        first = forecasts[0]
        check(
            all(f.buffered == first.buffered and f.remote == first.remote for f in forecasts)
            and len(first.extra) <= 4
            and abs(fsum([exp(first.neural), *(exp(v) for _, v in first.extra)]) - 1) < 2e-12,
            "unaligned or unnormalized prediction",
        )
        token = int(ids[len(ids) - 256 + i])
        trace["active"].append(first.admitted)
        trace["hit"].append(token in dict(first.remote))
        for j, name in enumerate(RULES):
            states[j], value, buffered = forecasts[j].observe(token, float(base[i]))
            trace[name].append(value)
            if j == 0:
                trace["buffer"].append(buffered)
            if not first.admitted:
                check(value == buffered, "changed a prediction while abstaining")
        trace["odds"].append(states[0].odds)
    expected = reference(rows, cut, ids, base)
    data = {k: np.asarray(v) for k, v in trace.items()}
    errors = {}
    for k, x in expected.items():
        if x.dtype == np.bool_:
            check(np.array_equal(x, data[k]), "inconsistent remote choices")
        else:
            errors[k] = float(np.abs(x - data[k]).max())
            check(errors[k] <= 2e-10, "wrong online loss or evidence")
    return data, errors


def capture(ids, bases, postings, cut):
    check(bases.shape == (2, 2, 256), "both F2 steps and neural widths required")
    result = {
        k: np.empty(bases.shape, dtype=bool if k in ("active", "hit") else np.float64)
        for k in FIELDS
    }
    maximum = {}
    for index in np.ndindex(2, 2):
        data, errors = episode(ids, bases[index], postings, cut)
        for k, row in result.items():
            row[index] = data[k]
        for k, d in errors.items():
            maximum[k] = max(maximum.get(k, 0), d)
    for k in ("active", "hit"):
        check((result[k] == result[k][0, 0]).all(), "proposal depends on neural treatment")
    return result, maximum

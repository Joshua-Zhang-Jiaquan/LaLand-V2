"""Offline reference checks for the frozen policies and the historical eight-token rule."""

import numpy as np

from dual_history import crop
from interval_copy import State as Eight
from mass_reference import reference
from restart_audit import check
from suffix_cache import engine
from .reader import State, RULES, ALL, CAP, unbounded

FIELDS = (*ALL, "gap", "alpha", "allowance")


def episode(postings, cut, ids, base, *, filtered=False):
    check(
        len(postings) == 256
        and type(cut) is int
        and 0 <= cut <= len(ids) - 260
        and base.dtype == np.float64
        and base.shape == (256,)
        and np.isfinite(base).all()
        and base.min() >= 0,
        "incomplete episode",
    )
    values = {k: np.empty(256, dtype=np.float64) for k in FIELDS}
    if filtered:
        values["filtered"] = np.empty_like(base)
        other = Eight()
    states = {k: State() for k in RULES}
    for i, row in enumerate(postings):
        forecasts = {k: s.predict(row, cut, k) for k, s in states.items()}
        q = forecasts["proposal"]
        check(
            all(
                x.buffered == q.buffered and x.full == q.full
                for x in forecasts.values()
            ),
            "child drift",
        )
        values["gap"][i] = q.gap
        values["alpha"][i] = q.alpha
        values["allowance"][i] = q.prior.allowance
        control = unbounded(q)
        if filtered:
            old = other.predict(row, cut)
        token = int(ids[i - 256])
        loss = float(base[i])
        for name, p in forecasts.items():
            states[name], cost, b, f = p.observe(token, loss)
            values[name][i] = cost
        values["buffer"][i] = b
        values["full"][i] = f
        values["uncapped"][i] = control.loss(token, loss)
        if filtered:
            other, result, near = old.observe(token, loss)
            check(near == b, "different filtered baseline")
            values["filtered"][i] = result

    check(
        np.all((values["gap"] >= 0) & (values["gap"] <= 1))
        and np.all((values["alpha"] >= 0) & (values["alpha"] <= 1))
        and np.all((values["allowance"] >= 0) & (values["allowance"] <= CAP)),
        "invalid coefficients",
    )
    # Independently compare the posterior of each history to the source scorer.
    for key, group in (
        ("buffer", [crop(row, cut) for row in postings]),
        ("full", postings),
    ):
        native, _ = engine.score(base, ids[-256:], group)
        check(
            np.max(np.abs(values[key] - native[2])) <= 2e-10,
            "changed child probability",
        )
    independent = reference(postings, cut, ids, base)
    check(set(independent) == set(FIELDS), "missing reference statistic")
    errors = {}
    for k in FIELDS:
        check(independent[k].shape == (256,), "unaligned reference")
        errors[k] = float(np.abs(independent[k] - values[k]).max())
        check(errors[k] <= 2e-10, "component reference disagreement on " + k)
    return values, errors


def summary(rows, errors):
    """Aggregate evidence of actual coefficient use without exposing any IDs."""
    d = np.stack([row["gap"] for row in rows])
    a = np.stack([row["alpha"] for row in rows])
    s = np.stack([row["allowance"] for row in rows])
    shared = (d > 1e-12) & (d < 1 - 1e-12)
    active = d > 1e-12
    return dict(
        recipients=len(rows),
        targets=int(d.size),
        changed=int(active.sum()),
        partial_overlap=int(shared.sum()),
        takes_full=int((active & (a == 1)).sum()),
        largest_gap=float(d.max()),
        lowest_allowance=float(s.min()),
        mean_weight_over_changes=float(a[active].mean()) if active.any() else None,
        max_error={k: max(e[k] for e in errors) for k in FIELDS},
    )


def pack(rows, pairs, historical):
    """Stack the intact, truncated and exchanged results, retaining complete reciprocal pairs."""
    keys = (*ALL, "filtered") if historical else ALL
    check(
        len(rows) == pairs * 2 and all(len(views) == 3 for views in rows), "wrong panel"
    )
    return {
        k: np.stack([row[k] for views in rows for row in views]).reshape(
            pairs, 2, 3, 256
        )
        for k in keys
    }

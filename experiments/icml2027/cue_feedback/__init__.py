"""A conditional second shift on a four-feature, causal copy gate."""

import numpy as np

from copy_state import Record, check, solve
from copy_state.controls import predict
from window_gain import fractions, summary

METHODS = ("A", "D", "G", "F", "T", "W")


def booleans(flags, shape):
    check(
        isinstance(flags, np.ndarray)
        and flags.shape == (*shape[:-1], 2)
        and flags.dtype == np.bool_
        and not np.any(flags[..., 1] & ~flags[..., 0]),
        "wrong lexical flags",
    )
    far, weak = flags[..., 0, None, None], flags[..., 1, None, None]
    return far, weak


def prepare(record, flags, baseline):
    far, weak = booleans(flags, record.u.shape)
    x = record.features()
    w = np.asarray(baseline["D"]["weights"], dtype=np.float64)
    check(w.shape == (4,) and np.isfinite(w).all(), "wrong baseline weights")
    d = x[..., :3] @ w[:3] + x[..., 3] * w[3]
    cost = record.changed(d)
    check(np.array_equal(cost, predict(record, baseline)["D"]), "base D changed")
    correction = Record(record.u + d, record.z + d, cost)
    return d, correction, {"G": x, "F": x * far, "T": x[..., :3] * weak, "W": x * weak}


def fit(record, flags, baseline):
    _, intermediate, features = prepare(record, flags, baseline)
    return {k: solve(intermediate, x) for k, x in features.items()}


def apply(record, flags, baseline, adjustments):
    d, intermediate, features = prepare(record, flags, baseline)
    check(set(adjustments) == set(features), "missing correction")
    columns = {"A": record.cost, "D": intermediate.cost}
    maximum = 0.0
    for k, x in features.items():
        u = np.asarray(adjustments[k]["weights"], dtype=np.float64)
        check(
            u.shape == (x.shape[-1],) and np.isfinite(u).all(),
            "invalid second-stage weights",
        )
        extra = x @ u
        columns[k] = record.changed(d + extra)
        second = intermediate.changed(extra)
        maximum = max(maximum, float(np.max(np.abs(columns[k] - second))))
        check(maximum < 1e-10, "sequential correction mismatch")
        if k != "G":
            unchanged = ~flags[..., 0 if k == "F" else 1]
            check(
                np.array_equal(columns[k][unchanged], columns["D"][unchanged]),
                "nonlocal edit",
            )
    return columns, maximum


def analyze(long, short, groups):
    """Pair full documents within each original domain. Positive values favor W."""
    check(
        tuple(long) == tuple(short) == METHODS
        and groups in (("early",), ("english", "chinese", "math", "qa")),
        "unexpected cohort or method",
    )
    n = 128 if len(groups) == 1 else 59
    for table in (long, short):
        for value in table.values():
            check(
                value.shape == (n * len(groups), 8, 32) and np.isfinite(value).all(),
                "invalid score",
            )
    for key in ("F", "T", "W"):
        check(np.array_equal(short["D"], short[key]), "changed local comparison")
    rng = np.random.default_rng(42)
    weights = [fractions(n, rng) for _ in groups]
    out = {}
    for name, sl in (
        ("all", slice(None)),
        ("first", slice(1)),
        ("later", slice(1, None)),
    ):
        cols = {}
        for tag, table in (("long", long), ("short", short)):
            for method, x in table.items():
                cols[tag + "_" + method] = x[..., sl].mean((1, 2))
        for method in METHODS[:-1]:
            cols[method + "_minus_W"] = cols["long_" + method] - cols["long_W"]
        for method in METHODS:
            cols[method + "_gain"] = cols["short_" + method] - cols["long_" + method]
        check(
            np.allclose(
                cols["D_minus_W"], cols["W_gain"] - cols["D_gain"], rtol=0, atol=1e-12
            ),
            "width algebra",
        )
        values = np.stack(list(cols.values()), -1).reshape(len(groups), n, -1)
        draws = sum(w @ mat for w, mat in zip(weights, values, strict=True)) / len(
            groups
        )
        out[name] = {
            k: summary(values[:, :, i], draws[:, i], groups) for i, k in enumerate(cols)
        }
    return out


def measure(full, short, flags, baseline, adjustments, groups):
    check(full.u.shape == short.u.shape, "mismatched widths")
    long, e = apply(full, flags, baseline, adjustments)
    local, f = apply(short, np.zeros_like(flags), baseline, adjustments)
    return dict(
        rows=len(full.u),
        blocks=flags.shape[0] * flags.shape[1],
        remote=int(flags[..., 0].sum()),
        weak=int(flags[..., 1].sum()),
        max_sequential_error=max(e, f),
        effects=analyze(long, local, groups),
        draws=10000,
        seed=42,
    )

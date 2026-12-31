"""Whole-source paired contrasts. Compute all endpoint changes on the same resamples."""

import math

import numpy as np

from data import check
from . import MODES


def valid(row, old):
    keys = {"first", "exact", "first_nll", "causal_nll"}
    if old:
        keys.add("stale")
    check(
        set(row) == keys
        and type(row["first"]) is type(row["exact"]) is int
        and 0 <= row["exact"] <= row["first"] <= 1
        and all(
            math.isfinite(row[k]) and row[k] >= 0 for k in ("causal_nll", "first_nll")
        ),
        "invalid neural response",
    )
    if old:
        check(
            type(row["stale"]) is int
            and row["stale"] in (0, 1)
            and row["stale"] + row["exact"] <= 1,
            "invalid stale response",
        )


def estimate(matrix, lengths, draws, *, cost=False, penalty=False):
    """Five modes by document by query. Each document contributes all its answers."""
    check(
        matrix.shape == (5, 8, 16)
        and lengths.shape == (8, 16)
        and np.isfinite(matrix).all()
        and np.isin(lengths, [3, 4]).all(),
        "incomplete paired responses",
    )
    weights = lengths if cost else np.ones_like(lengths)
    totals = (matrix * weights).sum(-1)
    weight = weights.sum(-1)
    direction = -1.0 if cost or penalty else 1.0

    def contrast(z):
        v = (z * weights * direction).sum(-1)
        draws_gain = v[draws].sum(1) / weight[draws].sum(1)
        return dict(
            gain=float(v.sum() / weight.sum()),
            interval=np.quantile(draws_gain, [0.025, 0.975]).tolist(),
            better=int((z * direction > 0).sum()),
            worse=int((z * direction < 0).sum()),
            languages={
                label: float(v[r].sum() / weight[r].sum())
                for r, label in ((slice(0, 4), "english"), (slice(4, 8), "chinese"))
            },
        )

    actual, intermediate, swapped, both, reversed_ = matrix
    cue = intermediate - actual
    order = swapped - actual
    crossed = both - swapped
    result = {
        "observed": {
            name: float(sum(row) / weight.sum()) if cost else int(sum(row))
            for name, row in zip(MODES, totals, strict=True)
        },
        "cue_gain": contrast(cue),
        "order_gain": contrast(order),
        "joint_gain": contrast(both - actual),
        "interaction": contrast(crossed - cue),
        "cue_over_reversed": contrast(intermediate - reversed_),
    }
    return result


def aggregate(records, task):
    docs = sorted(
        [row for row in records if row["meta"]["task"] == task],
        key=lambda row: (
            ("english", "chinese").index(row["meta"]["domain"]),
            row["meta"]["id"],
        ),
    )
    check(
        [d["meta"]["domain"] for d in docs] == ["english"] * 4 + ["chinese"] * 4
        and len({(d["meta"]["domain"], d["meta"]["id"]) for d in docs}) == 8
        and all(len(r["rows"]) == 16 for r in docs),
        "missing or duplicate documents",
    )
    rows = [item for d in docs for item in d["rows"]]
    fields = ("exact", "first", "causal_nll") + (("stale",) if task == "update" else ())
    lengths = np.array([row["tokens"] for row in rows]).reshape(8, 16)
    for row in rows:
        check(
            type(row["eligible"]) is type(row["reversal_changes"]) is bool
            and (row["eligible"] or not row["reversal_changes"])
            and set(row["values"]) == set(MODES),
            "unregistered path",
        )
        for stats in row["values"].values():
            valid(stats, task == "update")
            check(
                row["eligible"] or stats == row["values"]["actual"],
                "changed ineligible answer",
            )
        check(
            row["reversal_changes"]
            or row["values"]["reversed"] == row["values"]["intermediate"],
            "different score after identical reversal",
        )
    indices = np.random.default_rng(42).integers(4, size=(10000, 2, 4))
    indices[:, 1] += 4
    out = dict(
        queries=128,
        documents=8,
        tokens=int(lengths.sum()),
        eligible=sum(row["eligible"] for row in rows),
        reversal_changes=sum(row["reversal_changes"] for row in rows),
    )
    for field in fields:
        matrix = np.array(
            [[row["values"][name][field] for row in rows] for name in MODES]
        ).reshape(5, 8, 16)
        out[field] = estimate(
            matrix,
            lengths,
            indices.reshape(-1, 8),
            cost=field == "causal_nll",
            penalty=field == "stale",
        )
    return out

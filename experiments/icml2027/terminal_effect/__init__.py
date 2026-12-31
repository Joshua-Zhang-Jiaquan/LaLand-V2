"""Two-reader development contrasts at the largest common stage-end training cost."""

from bisect import bisect_left
from math import isfinite

import numpy as np

import boundary_snapshot as b
from cost_language import deltas
from window_gain import ARMS, STRATA, fractions, require, summary

GRIDS = {
    11394: (10882, 11002, 11008, 11136, 11264, 11392, 11394),
    11650: (11394, 11514, 11520, 11648, 11650),
    11778: (11650, 11770, 11778),
}
CLOCKS = ("credited_hours", "trainer_hours")
TARGET = 0.005
FIELDS = (
    "long",
    "short",
    "context",
    "first_long",
    "first_short",
    "first_context",
    "one_long",
    "two_long",
)


def _validate(step, clocks, values):
    require(type(step) is int and step in GRIDS, "unknown completed stage")
    for table in (clocks, values):
        require(
            isinstance(table, dict)
            and tuple(table) == GRIDS[step]
            and all(
                type(n) is int and isinstance(v, dict) and tuple(v) == ARMS
                for n, v in table.items()
            ),
            "incomplete or reordered stage grid",
        )
    seen = set()
    for arm in ARMS:
        last = dict.fromkeys(CLOCKS, 0.0)
        for n in GRIDS[step]:
            row = clocks[n][arm]
            require(
                isinstance(row, dict)
                and set(row) == set((*CLOCKS, "prefix_sha256"))
                and b.pin(row["prefix_sha256"])
                and row["prefix_sha256"] not in seen,
                "missing or repeated retained prefix",
            )
            seen.add(row["prefix_sha256"])
            require(
                all(
                    type(row[k]) in (float, int) and isfinite(row[k]) and row[k] > last[k]
                    for k in CLOCKS
                )
                and row["trainer_hours"] >= row["credited_hours"],
                "invalid cumulative clocks",
            )
            last = row
            x = values[n][arm]
            require(
                isinstance(x, np.ndarray)
                and not np.ma.isMaskedArray(x)
                and x.dtype == np.float64
                and x.shape == (256, 4)
                and np.isfinite(x).all()
                and (x >= 0).all(),
                "expected finite nonnegative FP64 development losses",
            )


def _bracket(grid, times, budget):
    """Select indices exclusively from cumulative costs in the completed grid."""
    j = bisect_left(times, budget)
    if j == 0 and times[0] > budget:
        return None
    exact = times[j] == budget
    i = j if exact else j - 1
    w = 0.0 if exact else (budget - times[i]) / (times[j] - times[i])
    require(exact or 0 < w < 1, "unresolved interpolation weight")
    return dict(
        earlier=grid[i],
        later=grid[j],
        later_weight=w,
        exact=exact,
        earlier_positions=b.positions(grid[i]),
        later_positions=b.positions(grid[j]),
        earlier_cost=times[i],
        later_cost=times[j],
    )


def _score(one, two, weights):
    data = np.column_stack((deltas(one, two), one[:, 1], two[:, 1])).reshape(4, 64, -1)
    boot = sum(w @ x for w, x in zip(weights, data, strict=True)) / 4
    require(
        np.isfinite(boot).all()
        and (boot[:, 6] > 0).all()
        and (data[:, :, 6].mean(axis=1) > 0).all(),
        "undefined one-read loss ratio",
    )
    cells = {key: summary(data[:, :, i], boot[:, i], STRATA) for i, key in enumerate(FIELDS)}
    # mean(one - two) / mean(one) evaluates 1 - mean(two) / mean(one)
    # without cancellation. The denominator varies with each paired draw.
    gain, reference = cells["long"], cells["one_long"]
    point = gain["mean"] / reference["mean"]
    ci = np.quantile(boot[:, 0] / boot[:, 6], (0.025, 0.975)).tolist()
    domains = {k: gain["by_domain"][k] / reference["by_domain"][k] for k in STRATA}
    require(all(map(isfinite, (point, *ci, *domains.values()))), "nonfinite loss ratio")
    cells["relative"] = dict(
        mean=point,
        ci95=ci,
        by_domain=domains,
        positive_estimate=point > 0,
        positive_lower=ci[0] > 0,
        target=TARGET,
        estimate_at_target=point >= TARGET,
        lower_above_target=ci[0] > TARGET,
    )
    return cells


def _pair(grid, arms, clock, clocks, values, weights):
    end = grid[-1]
    times = {a: [float(clocks[n][a][clock]) for n in grid] for a in arms}
    one, two = (times[a][-1] for a in arms)
    budget = min(one, two)
    spans = {a: _bracket(grid, t, budget) for a, t in times.items()}
    overhead = two / one - 1
    require(isfinite(overhead), "nonfinite clock overhead")
    effects = dict(same=_score(*(values[end][a] for a in arms), weights))
    info = dict(
        step=end,
        positions=b.positions(end),
        budget=budget,
        baseline_cost=one,
        cost=two,
        start=grid[0],
        start_positions=b.positions(grid[0]),
        start_costs={a: t[0] for a, t in times.items()},
        overhead_hours=two - one,
        relative_overhead=overhead,
        brackets=spans,
        effects=effects,
    )
    if None in spans.values():
        return dict(
            **info,
            bracketed=False,
            reason="before_first",
            first_interval=None,
            observed_signs_disagree=None,
            caution=True,
        )
    earlier, later, estimate = [], [], []
    for arm in arms:
        d = spans[arm]
        x, y = (values[d[k]][arm] for k in ("earlier", "later"))
        w = d["later_weight"]
        earlier.append(x)
        later.append(y)
        estimate.append(x if d["exact"] else (1 - w) * x + w * y)
    for key, arrays in (("before", earlier), ("after", later), ("interpolated", estimate)):
        effects[key] = _score(*arrays, weights)
    first = any(not d["exact"] and d["earlier"] == grid[0] for d in spans.values())
    lo, hi = (effects[k]["relative"]["mean"] for k in ("before", "after"))
    disagree = bool(np.sign(lo) != np.sign(hi))
    return dict(
        **info,
        bracketed=True,
        reason=None,
        first_interval=first,
        observed_signs_disagree=disagree,
        caution=first or disagree,
    )


def comparisons(step, clocks, values):
    """Return F and H separately under each clock. Positive gains favor two reads.

    The caller authenticates retained prefixes, pairing and development reports.
    Columns are short, long, short first and long first. The two observed brackets
    both compare with the reader held at the endpoint. An exact observation uses
    the same step twice. Only the equal-position result survives absent overlap.
    A sign disagreement includes zero against a nonzero estimate. Pointwise
    intervals condition on these times and omit interpolation and timing error.
    """
    try:
        _validate(step, clocks, values)
        rng = np.random.default_rng(42)
        weights = [fractions(64, rng) for _ in STRATA]
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            return {
                f: {
                    clock: _pair(GRIDS[step], (f + "1", f + "2"), clock, clocks, values, weights)
                    for clock in CLOCKS
                }
                for f in ("F", "H")
            }
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("nonfinite terminal estimate") from exc

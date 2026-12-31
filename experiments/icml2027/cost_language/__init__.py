"""Paired language loss at equal position counts and interpolated training clocks."""

from bisect import bisect_left
from math import isfinite
import numpy as np

from window_gain import STRATA, fractions, require, summary


def bracket(times, point):
    """Using clocks only, return two observed steps and a convex weight for the later one."""
    steps = sorted(times)
    t = [times[i] for i in steps]
    require(
        steps
        and all(type(i) is int and i % 128 == 0 and 9088 <= i <= 10880 for i in steps)
        and all(b - a == 128 for a, b in zip(steps, steps[1:]))
        and all(isfinite(v) and v > 0 for v in t + [point])
        and all(b > a for a, b in zip(t, t[1:])),
        "incomplete or nonmonotonic clocks",
    )
    j = bisect_left(t, point)
    if j < len(t) and point == t[j]:
        return steps[j], steps[j], 0.0
    if j == 0 or j == len(t):
        return None
    return steps[j - 1], steps[j], (point - t[j - 1]) / (t[j] - t[j - 1])


def deltas(one, two):
    """Columns are short NLL, long NLL, short first, long first, all in nats."""
    require(
        one.shape == two.shape == (256, 4)
        and np.isfinite(one).all()
        and np.isfinite(two).all()
        and min(one.min(), two.min()) >= 0,
        "bad development values",
    )
    s, l, sf, lf = (one - two).T
    return np.stack([l, s, l - s, lf, sf, lf - sf], axis=-1)


def paired(controls, treatment, weight):
    require(len(controls) == 3 and 0 <= weight <= 1, "missing observed controls")
    same, lo, hi = controls
    estimated = lo + (hi - lo) * weight
    data = np.stack([deltas(c, treatment) for c in (same, lo, hi, estimated)], axis=-2)
    require(
        np.allclose(
            data[:, 3],
            data[:, 1] * (1 - weight) + data[:, 2] * weight,
            rtol=0,
            atol=1e-12,
        ),
        "inconsistent interpolation",
    )
    x = data.reshape(4, 64, -1)
    rng = np.random.default_rng(42)
    draws = sum(fractions(64, rng) @ block for block in x) / 4
    keys = ("long", "short", "context", "first_long", "first_short", "first_context")
    result = {}
    for n, mode in enumerate(("same", "before", "after", "interpolated")):
        result[mode] = {}
        for j, k in enumerate(keys):
            i = n * len(keys) + j
            result[mode][k] = summary(x[:, :, i], draws[:, i], STRATA)
    return result


def estimate(costs, cost, step, one, two):
    require(step in costs, "missing equal-position control")
    config = dict(
        treated_step=step,
        cost=cost,
        baseline_cost=costs[step],
        relative_overhead=cost / costs[step] - 1,
    )
    spec = bracket(costs, cost)
    if spec is None:
        control = one(step)
        same = paired([control] * 3, two, 0.0)["same"]
        if cost < costs[min(costs)]:
            reason = "before_first"
        elif max(costs) < 10880:
            reason = "pending"
        else:
            reason = "stage_exhausted"
        return dict(**config, bracketed=False, reason=reason, effects={"same": same})
    a, b, w = spec
    measures = paired([one(step), one(a), one(b)], two, w)
    return dict(
        **config,
        bracketed=True,
        earlier=a,
        later=b,
        earlier_cost=costs[a],
        later_cost=costs[b],
        later_weight=w,
        effects=measures,
        positive_estimate=bool(measures["interpolated"]["long"]["ci95"][0] > 0),
        positive_both_observed=bool(
            min(measures[z]["long"]["ci95"][0] for z in ("before", "after")) > 0
        ),
    )

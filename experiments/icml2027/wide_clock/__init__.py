"""Clock-matched, within-family development effects at the 131K training stage."""

from bisect import bisect_left
from math import isclose, isfinite

from cost_language import paired
from cost_language.run import CLOCKS
from boundary_snapshot import positions
from window_gain import STRATA, require

GRID = (11008, 11136, 11264, 11392)
TARGETS = GRID[1:3]


def bracket(times, point):
    """Take only a contiguous prefix of ordinary saves within this stage."""
    steps = sorted(times)
    values = [times[n] for n in steps]
    require(
        steps
        and all(type(n) is int for n in steps)
        and tuple(steps) == GRID[: len(steps)]
        and all(type(v) in (int, float) and isfinite(v) and v > 0 for v in [point, *values])
        and all(a < b for a, b in zip(values, values[1:])),
        "invalid or incomplete 131K clock grid",
    )
    i = bisect_left(values, point)
    if i < len(values) and point == values[i]:
        return steps[i], steps[i], 0.0
    if i == 0 or i == len(values):
        return None
    return steps[i - 1], steps[i], (point - values[i - 1]) / (values[i] - values[i - 1])


def estimate(times, cost, step, controls, corrected):
    """Return both observed endpoints and paired estimates, or equal-position alone."""
    require(type(step) is int and step in TARGETS and step in times, "unknown endpoint")
    spec = bracket(times, cost)
    fixed = dict(
        treated_step=step,
        cost=cost,
        baseline_cost=times[step],
        relative_overhead=cost / times[step] - 1,
    )
    same = controls[step]
    if spec is None:
        reason = (
            "before_first"
            if cost < times[GRID[0]]
            else ("stage_exhausted" if GRID[-1] in times else "pending")
        )
        observed = paired([same] * 3, corrected, 0.0)["same"]
        return dict(**fixed, bracketed=False, reason=reason, effects={"same": observed})
    a, b, w = spec
    result = paired([same, controls[a], controls[b]], corrected, w)
    return dict(
        **fixed,
        bracketed=True,
        earlier=a,
        later=b,
        later_weight=w,
        earlier_cost=times[a],
        later_cost=times[b],
        earlier_positions=positions(a),
        later_positions=positions(b),
        effects=result,
        positive_estimate=bool(result["interpolated"]["long"]["ci95"][0] > 0),
        positive_both_observed=all(result[k]["long"]["ci95"][0] > 0 for k in ("before", "after")),
    )


def check_same(observed, reference, key):
    """Cross-check all available paired signs, per-domain means and intervals."""

    def fields(cell):
        return [cell["mean"], *cell["ci95"], *(cell["by_domain"][d] for d in STRATA)]

    for zone, prefix in (("all", ""), ("first", "first_")):
        for field, suffix in (("long", ""), ("context", "_context")):
            a = fields(observed[prefix + field])
            b = fields(reference[zone][key + suffix])
            require(
                all(isclose(x, y, rel_tol=0, abs_tol=2e-12) for x, y in zip(a, b, strict=True)),
                "unmatched equal-position effect",
            )


def comparisons(step, clocks, values, effects):
    result = {}
    for family in "FH":
        one, two = family + "1", family + "2"
        controls = {n: v[one] for n, v in values.items()}
        result[family] = {}
        for k in CLOCKS:
            times = {n: v[one][k] for n, v in clocks.items()}
            obj = estimate(times, clocks[step][two][k], step, controls, values[step][two])
            check_same(obj["effects"]["same"], effects, two + "_vs_" + one)
            result[family][k] = obj
    return result

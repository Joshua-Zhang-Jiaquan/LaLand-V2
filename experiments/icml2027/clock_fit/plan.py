"""One score-independent development timing proposal and fixed-target sensitivity checks."""

import math
from pathlib import Path

from crossing_review.observation import require

from . import _rule as rule
from .reports import PARTS, SECONDS, TEACHER, TOKENS, anchors, screen

SCENARIOS = (
    "nominal",
    "exit_average",
    "profile_only",
    "train_only",
    "cost_minus_10pct",
    "cost_plus_10pct",
    "restart_30s",
)


def rate(data, scenario):
    exit_hours, prep = data["trainer_exit_hours"], data["teacher_hours"]
    components = data["components"]
    if scenario in ("profile_only", "train_only"):
        speed = data[scenario.removesuffix("_only") + "_positions_per_second"]
        components = dict(ordinary=TOKENS / speed / SECONDS, evaluation=0.0, save=0.0, final=0.0)
    elif scenario == "exit_average" or components is None:
        components = dict(ordinary=exit_hours / rule.SCREEN, evaluation=0.0, save=0.0, final=0.0)
    multiplier = {"cost_minus_10pct": 0.9, "cost_plus_10pct": 1.1}.get(scenario, 1.0)
    return dict(
        start=exit_hours + prep, preparation=prep, **{p: multiplier * components[p] for p in PARTS}
    )


def horizon(rates, extra=0.0):
    cap = min(rule.forecast(r, rule.END) for r in rates.values()) + extra
    require(math.isfinite(cap) and cap > 0, "invalid projected endpoint")
    lo = max(rule.LOW * cap, max(r["start"] for r in rates.values()) + 0.10)
    hi = rule.HIGH * cap
    return dict(low=lo, high=hi, minimum_endpoint=cap, overlap=lo <= hi)


def future(r, target, *, extra=0.0):
    """Price future updates only. No invented 512-step publication trace."""

    def price(step):
        return rule.forecast(r, step) + extra

    end = price(rule.END)
    result = dict(endpoint=end, continuation_hours=end - r["start"])
    if target is None:
        return result
    upper = target * (1 + rule.TOLERANCE)

    def seconds(step):
        return (price(step) - r["start"]) * SECONDS

    first, grid, pauses = None, None, []
    for step in range(rule.SCREEN + 1, rule.END + 1):
        cost = price(step)
        if cost < target:
            continue
        if first is None:
            first = step
        if step % rule.GRID == 0:
            grid = dict(
                step=step,
                total_hours=cost,
                elapsed_seconds=seconds(step),
                overshoot=cost / target - 1,
                slack_seconds=(upper - cost) * SECONDS,
            )
            break
        if cost <= upper:
            pauses.append(step)
    pause = None
    if pauses:
        pause = dict(
            steps=[pauses[0], pauses[-1]],
            count=len(pauses),
            elapsed_seconds=[seconds(pauses[0]), seconds(pauses[-1])],
        )
    if grid is None:
        status = "below_target"
    elif grid["total_hours"] <= upper:
        status = "grid_in_window"
    else:
        status = "pause_only" if pauses else "overshoot"
    return dict(**result, first_update=first, grid=grid, off_grid_pause=pause, status=status)


def estimate(screens):
    require(2 <= len(screens) <= 4, "two to four arms required")
    nominal = {name: rate(item, "nominal") for name, item in screens.items()}
    bounds = horizon(nominal)
    target = rule.target(nominal)["target_hours"] if bounds["overlap"] else None
    scenarios = {}
    for scenario in SCENARIOS:
        rates = {k: rate(v, scenario) for k, v in screens.items()}
        extra = 30 / SECONDS if scenario == "restart_30s" else 0.0
        arms = {k: future(v, target, extra=extra) for k, v in rates.items()}
        counts = None
        if target is not None:
            counts = {
                status: sum(arm["status"] == status for arm in arms.values())
                for status in ("grid_in_window", "pause_only", "overshoot", "below_target")
            }
        scenarios[scenario] = dict(
            arms=arms,
            projected_counts=counts,
            search=horizon(rates, extra),
            total_continuation_hours=sum(r["continuation_hours"] for r in arms.values()),
        )
    return dict(
        estimate_only=True,
        matched_cost=False,
        selection_ready=False,
        status="projected_window" if target is not None else "no_common_window",
        hours_unit="H100_hours",
        boards=rule.BOARD_COUNT,
        tolerance=rule.TOLERANCE,
        window_seconds=None if target is None else target * rule.TOLERANCE * SECONDS,
        target_hours=target,
        upper_hours=None if target is None else target * (1 + rule.TOLERANCE),
        window_from_exit_seconds=(
            None
            if target is None
            else {
                name: [(t - r["start"]) * SECONDS for t in (target, target * (1 + rule.TOLERANCE))]
                for name, r in nominal.items()
            }
        ),
        search=bounds,
        nominal_rates=nominal,
        scenarios=scenarios,
    )


def plan(folder, runs, *, panel=None, sha256=None):
    require(
        2 <= len(runs) <= 4
        and all(type(n) is int and 7 <= n <= 38 for n in runs)
        and len(set(runs)) == len(runs),
        "choose two to four different S07 to S38 screens",
    )
    table = anchors(panel, sha256)
    items = dict(screen(Path(folder), number, table) for number in sorted(runs))
    return dict(
        **estimate(items),
        reports=items,
        anchors_sha256=sha256,
        teacher_clock_sha256=TEACHER if any(v["teacher_hours"] for v in items.values()) else None,
    )

"""Prospective common-clock design. No target-outcome data, job access or pause writer."""

import math
from statistics import median

from data import check
from finalist_dev import clocks

LOW = .72
HIGH = .86
TOLERANCE = .02
BOARD_COUNT = 8
GRID = 128
SCREEN = 512
END = 2048


def rate(snapshot, rows):
    """Estimate recurrent training and publication costs from the original 512 updates."""
    check(snapshot["qualified"] is True and snapshot["step"] == len(rows) == SCREEN,
          "complete measured screen required")
    h = [0.]
    for j, row in enumerate(rows, 1):
        check(row["step"] == j and row["stage"] == 0 and row["batch"] == 32
              and row["width"] == 16384 and row["tokens"] == j * clocks.PER_STEP
              and clocks.positive(row["hours"]) and row["hours"] > h[-1]
              and clocks.positive(row["seconds"]), "invalid measured update")
        h.append(row["hours"])
    teacher = snapshot["teacher_hours"]
    check(h[-1] == snapshot["hours"] <= snapshot["exit_hours"]
          and math.isfinite(snapshot["exit_hours"])
          and type(teacher) in (float, int) and math.isfinite(teacher) and teacher >= 0
          and bool(teacher) == bool(snapshot["teacher"]), "clock or teacher mismatch")
    # Ignore the first twenty steps, ordinary evaluation jumps and saves.
    steady = [h[i] - h[i-1] for i in range(21, SCREEN) if i % GRID not in (0, 1)]
    typical = median(steady)
    # Use middle scores for routine delays, start and endpoint score full retrieval.
    eval_cost = max(0., median([h[i] - h[i-1] for i in (256, 384)]) - typical)
    save_cost = max(0., median([h[i+1] - h[i] for i in (128, 256, 384)]) - typical)
    final = max(eval_cost, h[512] - h[511] - typical)
    check(typical > 0 and typical >= .8 * median(r["seconds"] for r in rows[20:])
          * BOARD_COUNT / 3600, "clock too short for observed update times")
    return dict(start=snapshot["exit_hours"] + teacher, ordinary=typical, evaluation=eval_cost,
                save=save_cost, final=final, preparation=teacher)


def forecast(rate, step):
    """Price before persistence, as in the trainer's checkpoint clock."""
    check(type(step) is int and SCREEN < step <= END, "continuation step")
    n = step - SCREEN
    return (rate["start"] + n * rate["ordinary"] + (n // GRID) * rate["evaluation"]
            + ((n - 1) // GRID) * rate["save"]
            + (rate["final"] - rate["evaluation"] if step == END else 0.))


def target(rates):
    """Deterministic development timing proposal, calculated before any continuation.

    Prefer a natural joint grid crossing. Otherwise maximize the number of arms
    forecast to need no pause, then minimize overshoot around the window center.
    Only measured publication history can establish eligibility.
    """
    check(2 <= len(rates) <= 4, "need two to four arms")
    estimates = {}
    for name, r in sorted(rates.items()):
        check(set(r) == {"start", "ordinary", "evaluation", "save", "final", "preparation"}
              and all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in r.values())
              and r["ordinary"] > 0 and r["start"] > r["preparation"]
              and r["final"] >= r["evaluation"], "invalid estimates")
        estimates[name] = {j: forecast(r, j) for j in range(SCREEN + GRID, END + 1, GRID)}
    cap = min(z[END] for z in estimates.values())
    lo = max(LOW * cap, max(r["start"] for r in rates.values()) + .10)
    hi = HIGH * cap
    check(0 < lo <= hi, "no common continuation horizon")
    center = 1 + TOLERANCE / 2
    grid = {lo, hi}
    # Thresholds may be covered by overlapping grid windows even when neither
    # center is covered by the other. Consider each boundary and the midpoints.
    for ticks in estimates.values():
        for h in ticks.values():
            grid.update(v for v in (h / (1 + TOLERANCE), h / center, h) if lo <= v <= hi)
    values = sorted(grid)
    grid.update((a + b) / 2 for a, b in zip(values, values[1:]))

    def projection(t):
        out = {}
        for k, ticks in estimates.items():
            step, cost = next((j, v) for j, v in ticks.items() if v >= t)
            upper = t * (1 + TOLERANCE)
            out[k] = dict(
                step=step, cost=cost, projected_match=cost <= upper + 1e-12,
                estimated_endpoint=ticks[END],
                ordinary_steps_in_window=(upper - t) / rates[k]["ordinary"],
            )
        return out

    def order(t):
        p = projection(t)
        offsets = [abs(d["cost"] / t - center) for d in p.values() if d["projected_match"]]
        return -len(offsets), max(offsets, default=0.), sum(offsets), -t

    chosen = min(grid, key=order)
    return dict(estimate_only=True, target_hours=chosen, upper_hours=chosen * (1 + TOLERANCE),
                tolerance=TOLERANCE, seconds_in_window=chosen * TOLERANCE * 3600 / BOARD_COUNT,
                bounds=[lo, hi], rates=rates, projections=projection(chosen))

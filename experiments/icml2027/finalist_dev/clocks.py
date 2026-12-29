"""Chronological matched-cost selection without reading predictions or choosing by score."""

import math

from data import check
from evaluation.long_context import digest, is_hash


VERSION = "first-committed-trainer-clock-v1"
SCREEN = 512
END = 2048
PER_STEP = 524288
GRID = 128


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def bounds(target, tolerance):
    check(
        positive(target) and type(tolerance) in (float, int) and 0 <= tolerance <= 0.02,
        "invalid registered cost window",
    )
    return target, target * (1 + tolerance)


def compact(rows, events):
    """Reduce the complete reconciled training and cost histories, including continuation exits.

    The caller verifies the two complete logs independently and retains their original files.
    Only committed post-update clocks and a compact publication record leave this function.
    """
    rows = list(rows)
    events = list(events)
    check(SCREEN <= len(rows) <= END, "require a complete screen or a continuation")
    hours = []
    previous = 0.0
    for step, row in enumerate(rows, 1):
        h = row["hours"]
        check(
            row["step"] == step
            and row["tokens"] == step * PER_STEP
            and row["width"] == 16384
            and row["batch"] == 32
            and row["stage"] == 0
            and positive(h)
            and h > previous,
            "missing update or inconsistent trainer clock",
        )
        hours.append(h)
        previous = h
    updates = 0
    checkpoints = []
    exits = {}
    previous = 0.0
    current_attempt = None
    for event in events:
        h, action, step = event["hours"], event["event"], event["step"]
        check(
            positive(h)
            and h >= previous
            and type(step) is int
            and 1 <= step <= len(rows)
            and action in ("update", "checkpoint", "restored", "replayed", "exit"),
            "invalid cost chronology",
        )
        if action == "update":
            check(
                step == updates + 1 and previous <= hours[step - 1] <= h,
                "ambiguous update or conflicting clocks",
            )
            if current_attempt is None:
                current_attempt = event["attempt"]
            updates = step
        if action in ("checkpoint", "exit", "update"):
            check(step == updates and event["attempt"] == current_attempt, "attempt divergence")
        if action == "checkpoint":
            check(not checkpoints or checkpoints[-1] < step, "duplicate publication")
            checkpoints.append(step)
        if action == "exit":
            check(
                checkpoints and checkpoints[-1] == step and str(step) not in exits,
                "ambiguous attempt boundary",
            )
            exits[str(step)] = h
            current_attempt = None
        previous = h
    check(
        updates == len(rows)
        and events[-1]["event"] == "exit"
        and str(SCREEN) in exits
        and checkpoints[-1] == len(rows)
        and set(range(GRID, len(rows) + 1, GRID)) <= set(checkpoints),
        "uncommitted history or missing regular checkpoint",
    )
    return dict(
        protocol=VERSION,
        hours=hours,
        published=checkpoints,
        exits=exits,
        training=digest(rows),
        costs=digest(events),
    )


def check_clock(clock, screen, endpoint):
    """Bind both verified aggregate snapshots to the same sequence of post-update clocks."""
    steps = clock["published"]
    h = clock["hours"]
    check(
        clock["protocol"] == VERSION
        and is_hash(clock["training"])
        and is_hash(clock["costs"])
        and len(h) == endpoint["step"]
        and all(positive(x) for x in h)
        and all(a < b for a, b in zip(h, h[1:]))
        and steps == sorted(set(steps))
        and all(type(k) is int and 1 <= k <= len(h) for k in steps)
        and set(range(GRID, len(h) + 1, GRID)) <= set(steps)
        and set(map(int, clock["exits"])) <= set(steps),
        "invalid clock trace",
    )
    for row in (screen, endpoint):
        step = row["step"]
        check(
            row["hours"] == h[step - 1]
            and row["exit_hours"] == clock["exits"][str(step)]
            and row["hours"] <= row["exit_hours"]
            and step in steps,
            "unrelated clock trace",
        )


def choose(clock, *, target, tolerance, teacher_hours=0.0):
    """Choose the first published continuation checkpoint at or after the lower bound.

    Publication events include pauses. Missing a selected payload fails verification later,
    without shifting selection to the next checkpoint.
    """
    lo, hi = bounds(target, tolerance)
    check(teacher_hours == 0 or positive(teacher_hours), "invalid teacher price")
    h = clock["hours"]
    check(h[SCREEN - 1] + teacher_hours < lo, "target already reached in screen")

    def first(indices):
        for step in indices:
            hours = h[step - 1] + teacher_hours
            if hours >= lo:
                return dict(
                    step=step,
                    trainer_hours=h[step - 1],
                    total_hours=hours,
                    relative_overshoot=hours / lo - 1,
                    within_target=hours <= hi,
                )
        return None

    published = first(s for s in clock["published"] if s > SCREEN)
    grid = first(range(SCREEN + GRID, len(h) + 1, GRID))
    crossing = first(range(SCREEN + 1, len(h) + 1))
    return dict(
        target=lo,
        upper=hi,
        first_update=crossing,
        grid=grid,
        published=published,
        eligible=published is not None and published["within_target"],
    )


def forecast(screens, *, target, tolerance=0.02):
    """Screen extrapolation only. A linear continuation cannot predict replay/save overhead."""
    lo, hi = bounds(target, tolerance)
    predictions = {}
    for name, item in screens.items():
        check(item["step"] == SCREEN and item["qualified"], "missing qualified screen")
        teacher = item["teacher_hours"]
        start = item["exit_hours"] + teacher
        check(start < lo, "target before extension")
        slope = item["hours"] / SCREEN
        first = SCREEN + math.ceil((lo - start) / slope)
        grid = ((first + GRID - 1) // GRID) * GRID
        t = start + (grid - SCREEN) * slope
        predictions[name] = dict(
            start=start,
            first_step=first,
            grid_step=grid,
            grid_hours=t,
            predicted_grid_match=grid <= END and lo <= t <= hi,
            predicted_step_window=(hi - lo) / slope,
            teacher_hours=teacher,
        )
    return dict(basis="screen extrapolation only", target=lo, upper=hi, runs=predictions)

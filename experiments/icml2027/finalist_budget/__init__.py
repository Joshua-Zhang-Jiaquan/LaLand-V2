"""Conditional 200M confirmation costs and common-clock checks. No selection or target."""

from dataclasses import dataclass
from itertools import product
import json
import math

import confirmation_window as window
from . import sources
from .sources import BATCH, LOOP, SINGLE, require

# Width, last step and global rows. Only the final 16K update has a different shape.
STAGES = (
    (16384, 8834, 32),
    (65536, 10882, 16),
    (131072, 11394, 16),
    (262144, 11650, 16),
    (524288, 11778, 16),
)
ALIGN = 15936 * 16
TOTAL = 10**10
FINAL = 524288 * 16
START = TOTAL - 128 * FINAL
LAUNCH_SECONDS = 30
BANDS = [0, 0.5, 1]
SLOW = (1, 2, 4, 8, 16)


@dataclass
class PathCost:
    decisions: list
    records: list
    stage_hours: list
    extra_pin: float = 0
    work: dict | None = None

    @property
    def base(self):
        return math.fsum(self.stage_hours)

    def summary(self):
        return dict(
            stage_hours=self.stage_hours,
            completion_before_extra_pin=self.base,
            max_extra_pin=self.extra_pin,
            forced_524k_evaluation=self.records[0] - self.decisions[1],
            decision_11650=self.decisions[0],
            decision_11778=self.decisions[-1],
            work=self.work,
        )


def positions():
    start = 1
    for width, last, rows in STAGES:
        normal = last - start + 1
        yield (normal - 1) * BATCH + ALIGN if start == 1 else normal * width * rows
        start = last + 1


def flat(speed):
    """Amortized price, without any further charges for this reference path."""
    require(type(speed) in (float, int) and math.isfinite(speed) and speed > 0)

    def price(n):
        return n * 8 / (3600 * speed)

    d = [price(START + i * FINAL) for i in range(129)]
    return PathCost(d, d[1:], list(map(price, positions())))


def cadence(rates, slowdown, *, scale_retrieval):
    """Untriggered clock and each possible first pin, keeping scored exposure fixed."""
    require(
        set(rates) == {"ordinary", "save", "evaluation", "final"}
        and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in rates.values())
        and rates["evaluation"] <= rates["final"]
        and type(slowdown) in (int, float)
        and math.isfinite(slowdown)
        and slowdown >= 1
        and type(scale_retrieval) is bool
    )
    save, ordinary_dev = rates["save"], rates["evaluation"]

    def full(width):
        factor = width / 16384 if scale_retrieval else 1
        return ordinary_dev + factor * (rates["final"] - ordinary_dev)

    alarm = None
    decisions, records, stages = [], [], []
    counts = dict(launches=0, replays=0, writes=0, reloads=0, full=0, ordinary=0, repeat_131k=0)
    elapsed = extra = 0.0
    start = 1
    for index, (width, last, rows) in enumerate(STAGES):
        entered = elapsed
        profile = start + 119
        rate = rates["ordinary"] * (slowdown if index else 1)
        for step in range(start, last + 1):
            if step in (start, profile + 1):
                elapsed += LAUNCH_SECONDS / 450
                counts["launches"] += 1
            n = ALIGN if step == STAGES[0][1] else width * rows
            update = rate * n / BATCH
            if step == start + 1:
                # Discard the traced update and reload the first cursor before replay.
                elapsed += update + save
                counts["replays"] += 1
                counts["reloads"] += 1
            elapsed += update
            if alarm is None and elapsed >= 1.0:
                alarm = step
            mandatory = step in (start, start + 1, profile, last)
            retrieve = step in (128, 512, profile, last, alarm)
            score = step > 2 and (retrieve or step % 128 == 0)
            due = mandatory or score
            dev = (full(width) if retrieve else ordinary_dev) if score else 0
            if step >= window.LAST_SHORT:
                # Decision zero precedes both checks at the 262K boundary.
                decisions.append(elapsed)
                if step > window.LAST_SHORT:
                    records.append(elapsed + full(width))
                    # Charge only the work beyond an existing evaluation or write.
                    extra = max(extra, full(width) - dev + (0 if due else save))
            if score:
                counts["full" if retrieve else "ordinary"] += 1
                elapsed += dev
            if step == window.LAST_SHORT:
                elapsed += full(131072)
                counts["repeat_131k"] += 1
            if due:
                elapsed += save
                counts["writes"] += 1
            if mandatory:
                elapsed += save
                counts["reloads"] += 1
        stages.append(elapsed - entered)
        start = last + 1
    require(alarm is not None and 2 < alarm <= 8834)
    return PathCost(decisions, records, stages, extra, dict(**counts, hour_alarm_step=alarm))


def pair(a, b):
    clocks = {
        s: dict(
            candidate=dict(decisions=a.decisions, records=a.records),
            control=dict(decisions=b.decisions, records=b.records),
        )
        for s in window.SEEDS
    }
    check = window.project(clocks, bands=BANDS, tolerance=0.02)
    coarse = window.project(clocks, bands=[0, 1], tolerance=0.02)
    require(check["target"] is None and check["phase_limit"] == 2400)
    base = 3 * (a.base + b.base)
    high = base + 3 * (a.extra_pin + b.extra_pin)
    return dict(
        six_parent_hours=3 * (a.stage_hours[0] + b.stage_hours[0]),
        six_completion_hours_before_extra_pin=base,
        six_completion_hours_with_max_extra_pin=high,
        headroom_after_max_extra_pin=window.LIMIT - high,
        projected_hours_within_limit=high <= window.LIMIT,
        after_exclusive=check["final_stage_after"],
        through_inclusive=check["final_stage_through"],
        timing_windows=len(check["timing_windows"]),
        necessary_windows=len(check["necessary_windows"]),
        necessary_windows_without_half_split=len(coarse["necessary_windows"]),
    )


def scenario(arms):
    require(set(arms) == set(LOOP + SINGLE))
    return dict(
        arms={k: v.summary() for k, v in arms.items()},
        pairs={a + "-" + b: pair(arms[a], arms[b]) for a, b in product(LOOP, SINGLE)},
    )


def report():
    inputs = sources.load()
    require(sum(positions()) == TOTAL and window.SEEDS == ("42", "43", "44"))
    scenarios = {
        name: scenario({k: flat(v[name]) for k, v in inputs.items()})
        for name in ("profile_rate", "rate_from_2048")
    }
    for slow, scale in [(1, False)] + [(m, True) for m in SLOW]:
        name = f"later_{slow}x" if scale else "later_1x_flat_retrieval"
        scenarios[name] = scenario(
            {
                k: cadence(v["clock_estimates"], slow, scale_retrieval=scale)
                for k, v in inputs.items()
            }
        )
    return dict(
        protocol="finalist-budget-v1",
        projection_only=True,
        scheduler_authenticated=False,
        target_selected=False,
        selection_ready=False,
        sources=sources.FILES,
        rules_sha256=sources.MANIFEST,
        units=dict(clock="trainer_h100_hours", rate="positions_per_second_per_8_h100"),
        assumptions=dict(
            seeds=list(window.SEEDS),
            identical_times_across_seeds=True,
            bands=BANDS,
            tolerance=0.02,
            phase_limit=2400,
            per_run_target_ceiling=400,
            launch_seconds=LAUNCH_SECONDS,
            reload_cost="one_save",
            later_cost_multipliers=list(SLOW),
            extra_pin_scope="one_conditional_524k_pin_per_run",
            observer_131k="separate_evaluation_allocation",
            gates_assumed_passed=True,
            staged_cost_basis="16k_ordinary_plus_explicit_events",
            staged_retrieval="linear_excess_over_ordinary_eval_except_flat_retrieval",
            flat_cost_basis="amortized_per_position_no_further_overhead",
            target_scope="common_within_524k_stage",
            stage_hours_order=[w for w, _, _ in STAGES],
        ),
        positions_by_width={str(w): p for (w, _, _), p in zip(STAGES, positions(), strict=True)},
        inputs=inputs,
        scenarios=scenarios,
    )


def encode(result):
    return json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n"

"""Compare two hypothetical eight-card timelines. No timing assumption is a measurement."""

from bisect import bisect_left, bisect_right
from itertools import accumulate
import math

from confirmation import stages
from costing import budget
from data import check
from ops import controller

ROLES = ("candidate", "control")
CARDS = 8
PHASE_LIMIT = 1600
WINDOW_HOURS = 120
# Keep this independent of the training iterator and the historical timing proxy.
PLAN = (
    (16384, 8833, 32),
    (15936, 1, 16),
    (65536, 2048, 16),
    (131072, 512, 16),
    (262144, 256, 16),
    (524288, 128, 16),
)
POSITIONS = tuple(accumulate(n * b for n, steps, b in PLAN for _ in range(steps)))
LAST = 11650
CAP = 524288


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def rates():
    """Historical matrix-rate approximation, split by actual worker execution mode."""
    return (budget.PACKED / budget.TRANSFER_WORK,) + (budget.STREAMED / budget.TRANSFER_WORK,) * 5


def _clock(speeds):
    check(
        type(speeds) in (tuple, list)
        and len(speeds) == 6
        and all(_number(r) and r > 0 for r in speeds),
        "six positive node rates required, including the streamed alignment step",
    )
    durations = [
        n * b * CARDS / (3600 * rate) for (n, _, b), rate in zip(PLAN, speeds, strict=True)
    ]
    clock = [0.0]
    for (_, steps, _), dt in zip(PLAN, durations, strict=True):
        base = clock[-1]
        clock.extend(base + i * dt for i in range(1, steps + 1))
    check(
        all(math.isfinite(b) and b > a for a, b in zip(clock, clock[1:])),
        "non-monotone trainer clock",
    )
    return clock


def _slot(clock, target, bands):
    step = bisect_left(clock, target)
    if step == len(clock):
        return None
    start = 0
    for index, end in enumerate(stages.EXPECTED_ENDS):
        if step <= end:
            break
        start = end
    baseline = POSITIONS[start - 1] if start else 0
    fraction = (POSITIONS[step - 1] - baseline) / (POSITIONS[end - 1] - baseline)
    return dict(
        step=step,
        positions=POSITIONS[step - 1],
        hours=clock[step],
        stage=index,
        band=min(len(bands) - 2, bisect_right(bands, fraction) - 1),
    )


def _crossing(clocks, target, bands, tolerance):
    slots = {k: _slot(clock, target, bands) for k, clock in clocks.items()}
    a, b = (slots[k] for k in ROLES)
    jointly_late = a is not None and b is not None and a["stage"] == b["stage"] == 4
    overshoot = gap = None
    if a is not None and b is not None:
        lo, hi = sorted([a["hours"], b["hours"]])
        overshoot = hi / target - 1
        gap = hi / lo - 1
    return dict(
        target=target,
        crossing=slots,
        both_exposed_524k=jointly_late,
        max_relative_overshoot=overshoot,
        relative_difference=gap,
        matched=(
            jointly_late
            and a["band"] == b["band"]
            and overshoot <= tolerance
            and gap <= tolerance + 1e-12
        ),
    )


def _late_overlap(clocks, bands, tolerance, ceiling=math.inf):
    # The pair of first-crossing steps is constant on each (previous, endpoint].
    # The largest target in each such interval minimizes relative overshoot.
    ends = sorted({min(ceiling, x) for clock in clocks.values() for x in clock[LAST + 1 :]})
    return any(_crossing(clocks, x, bands, tolerance)["matched"] for x in ends)


def project(*, speeds=None, reserve=0.2, target=None, bands=None, tolerance=0.02):
    """Evaluate frozen targets, or assess cost alone before the exposure bands are registered."""
    check(
        PLAN == budget.STAGES == stages.PLAN
        and CARDS == budget.CARDS
        and controller.PHASE_HOURS["transfer"] == budget.TIERS["1b"][0] == PHASE_LIMIT
        and budget.TIERS["1b"][1] == 2
        and controller.CAP == 32
        and sum(controller.PHASE_HOURS.values()) == 7500,
        "changed phase accounting",
    )
    check(
        _number(reserve)
        and 0 <= reserve < 1
        and _number(tolerance)
        and 0 <= tolerance <= 0.02
        and (target is None or (_number(target) and target > 0 and bands is not None)),
        "invalid target or reserve",
    )
    if bands is not None:
        check(
            type(bands) is list
            and len(bands) >= 2
            and all(_number(v) for v in bands)
            and bands[0] == 0
            and bands[-1] == 1
            and all(x < y for x, y in zip(bands, bands[1:])),
            "invalid exposure bands",
        )
    supplied = speeds is not None
    if not supplied:
        speeds = {k: rates() for k in ROLES}
    check(type(speeds) is dict and set(speeds) == set(ROLES), "two rate vectors required")
    clocks = {k: _clock(speeds[k]) for k in ROLES}
    update = sum(clock[-1] for clock in clocks.values())
    scheduled = update / (1 - reserve)
    wall = max(clock[-1] for clock in clocks.values()) / (CARDS * (1 - reserve))
    remaining = PHASE_LIMIT * (1 - reserve) - sum(x[8834] for x in clocks.values())
    needed = (
        (POSITIONS[-1] - POSITIONS[8833]) * 2 * CARDS / (3600 * remaining)
        if remaining > 0
        else None
    )
    # At the pre-terminal step's exact clock, that earlier step is the first crossing.
    begin = max(v[LAST] for v in clocks.values())
    finish = min(PHASE_LIMIT / 2, *(v[-1] for v in clocks.values()))
    return dict(
        necessary_target_window=dict(
            after_exclusive=begin, through_inclusive=finish, nonempty=begin < finish
        ),
        assumption="custom scenario" if supplied else "historical matrix-rate extrapolation",
        measured=False,
        reserve_fraction=reserve,
        transfer_limit=PHASE_LIMIT,
        forecast_including_reserve=scheduled,
        forecast_within_phase=scheduled <= PHASE_LIMIT,
        concurrent_wall_hours=wall,
        forecast_within_five_days=wall <= WINDOW_HOURS,
        minimum_common_long_node_rate=needed,
        role={
            k: dict(
                rates=list(speeds[k]),
                stage_end_hours=[v[i] for i in stages.EXPECTED_ENDS],
                update_hours=v[-1],
                adjustment_hours=v[8834] - v[8833],
            )
            for k, v in clocks.items()
        },
        target_alone_exceeds_phase=None if target is None else 2 * target > PHASE_LIMIT,
        projected_common_524k_band_possible=(
            None if bands is None else _late_overlap(clocks, bands, tolerance)
        ),
        projected_524k_band_possible_within_target_ceiling=(
            None if bands is None else _late_overlap(clocks, bands, tolerance, PHASE_LIMIT / 2)
        ),
        projected_match=(None if target is None else _crossing(clocks, target, bands, tolerance)),
    )

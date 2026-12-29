"""Fixed-rate scenarios only. Never read a job, credential, training row or sealed result."""

from dataclasses import dataclass
import math

from costing import budget

WIDTHS = (16384, 65536, 131072, 262144, 524288)
WINDOW = {"200m": 144, "1b": 120}
CARDS = 8
CAP = 32
PROFILE = 120
SYNTHETIC = (PROFILE + 1) * 16384 * 32
CALIBRATION_SLOTS = 4
PHASE = {"200m": (2400, 6), "1b": (1600, 2)}


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def require(condition):
    if not condition:
        raise ValueError("invalid calendar assumptions")


def historical(tier):
    require(tier in PHASE)
    ratio = budget.TRANSFER_WORK if tier == "1b" else 1
    return budget.PACKED / ratio, budget.STREAMED / ratio


def workers(other_cards):
    require(type(other_cards) is int and 0 <= other_cards <= CAP)
    return (CAP - other_cards) // CARDS


@dataclass(frozen=True)
class Segment:
    width: int
    kind: str
    steps: int
    packed: int
    streamed: int
    replay: int
    doublings: int

    def seconds(self, packed, stream, retention, repeat=False):
        # The 15,936 alignment update is streamed even on the first stage.
        extra = self.replay if repeat else 0
        return (self.packed + (extra if self.doublings == 0 else 0)) / packed + (
            self.streamed + (extra if self.doublings else 0)
        ) / (stream * retention**self.doublings)


def segments():
    schedule = budget.STAGES
    require(
        tuple(x[0] for x in schedule if x[0] != 15936) == WIDTHS
        and schedule[1] == (15936, 1, 16)
        and budget.CARDS == CARDS
        and all(budget.TIERS[k][:2] == v for k, v in PHASE.items())
    )
    out = []
    for width, steps, batch in (schedule[0], *schedule[2:]):
        step = width * batch
        power = (width // 16384).bit_length() - 1
        short = width == 16384
        out.append(
            Segment(
                width,
                "profile",
                PROFILE,
                step * PROFILE if short else 0,
                0 if short else step * PROFILE,
                step,
                power,
            )
        )
        remaining = steps - PROFILE
        require(remaining > 0)
        out.append(
            Segment(
                width,
                "continuation",
                remaining + int(short),
                step * remaining if short else 0,
                15936 * 16 if short else step * remaining,
                0,
                power,
            )
        )
    require(sum(v.packed + v.streamed for v in out) == 10**10)
    return tuple(out)


def timeout(seconds, calibration=False, observer=False):
    """Sufficient whole minutes to clear the nominal stop margin. A pause may still occur."""
    require(
        positive(seconds)
        and type(observer) is bool
        and type(calibration) is bool
        and not (calibration and observer)
    )
    for m in range(max(20, math.floor(seconds / 60)), (120 if observer else 2880) + 1):
        margin = 180 if calibration else min(1800, max(300, 6 * m))
        if seconds < 60 * m - margin:
            return m
    return None


def _settings(tier, packed, stream, retention, reserve):
    require(
        tier in PHASE
        and positive(packed)
        and positive(stream)
        and positive(retention)
        and retention <= 1
        and type(reserve) in (float, int)
        and 0 <= reserve < 1
    )
    # A single streamed 16K ceiling applies separately to each long width.
    require(positive(stream * retention**5))
    return PHASE[tier]


def _calibration(tier, packed, stream):
    if tier == "200m":
        return 0.0
    return CALIBRATION_SLOTS // 2 * SYNTHETIC * (1 / packed + 1 / stream)


def _limits(available, fixed, variable):
    return variable / (available - fixed) if fixed < available else None


def thresholds(tier, *, packed, retention=1.0, reserve=0.2, other_cards=0):
    """Common stream rate floors at a fixed packed rate. No overhead outside the reserve."""
    limit, arms = _settings(tier, packed, 1.0, retention, reserve)
    nodes = workers(other_cards)
    # For each budget or time inequality solve a + b/S <= limit for S in positions/s.
    terms = segments()
    fixed = sum(z.packed for z in terms) / packed / 3600 / (1 - reserve)
    variable = sum(z.streamed / retention**z.doublings for z in terms) / 3600 / (1 - reserve)
    cf = SYNTHETIC * 2 / packed / 3600 if tier == "1b" else 0.0
    cv = SYNTHETIC * 2 / 3600 if tier == "1b" else 0.0
    # Both inequalities must hold. This matters when the requested reserve is too small
    # even to absorb the repeated second updates. Never bill the replays twice.
    phys_p = sum(z.packed + (z.replay if not z.doublings else 0) for z in terms) / packed / 3600
    phys_s = (
        sum((z.streamed + (z.replay if z.doublings else 0)) / retention**z.doublings for z in terms)
        / 3600
    )

    def required(hours, waves):
        rates = [
            _limits(hours, cf + waves * x, cv + waves * y)
            for x, y in ((fixed, variable), (phys_p, phys_s))
        ]
        return max(rates) if None not in rates else None

    bill = required(limit / CARDS, arms)

    def floor(waves):
        return required(WINDOW[tier], waves)

    fluid = floor(max(1, arms / nodes)) if nodes else None
    whole = floor(math.ceil(arms / nodes)) if nodes else None

    def joint(calendar):
        return max(bill, calendar) if calendar is not None and bill is not None else None

    return dict(
        free_nodes=nodes,
        phase_limit=bill,
        calendar_fluid=fluid,
        calendar_whole_waves=whole,
        minimum_with_fluid_schedule=joint(fluid),
        minimum_with_whole_waves=joint(whole),
    )


def projection(tier, *, packed, stream, retention=1.0, reserve=0.2, other_cards=0):
    """The reserve absorbs trainer replays and ancillary costs. Keep a physical cross-check."""
    limit, arms = _settings(tier, packed, stream, retention, reserve)
    nodes = workers(other_cards)
    m = segments()
    calibration = _calibration(tier, packed, stream)
    # A profile repeats update 2. The first 120 successful updates count towards each stage.
    physical = [z.seconds(packed, stream, retention, True) for z in m]
    fresh = [z.seconds(packed, stream, retention) for z in m]
    batch = sum(fresh)
    per_arm = batch / (1 - reserve)
    feasible_arm = max(per_arm, sum(physical))

    def hours(seconds):
        return CARDS * seconds / 3600

    current = hours(calibration)
    total = current + arms * hours(per_arm)
    unreserved = current + arms * hours(sum(physical))
    # The post-65K 131K observer has its own job. It is outside trainer clock estimates.
    slots = CALIBRATION_SLOTS if tier == "1b" else 0
    before = hours(sum(fresh[:-2]))
    through = min(hours(batch), (limit - current) / arms)
    return dict(
        assumptions=dict(
            tier=tier,
            packed=packed,
            stream=stream,
            retention=retention,
            reserve=reserve,
            blocked_cards=other_cards,
        ),
        jobs_without_pauses=arms * (len(m) + 1) + slots,
        fresh_positions=arms * 10**10,
        physical_update_positions=arms * (10**10 + sum(z.replay for z in m)) + slots * SYNTHETIC,
        minimum_calibration_hours_at_rates=current,
        synthetic_common_min_minutes=(
            timeout(SYNTHETIC / min(packed, stream), True) if slots else None
        ),
        production_update_hours_per_arm=hours(batch),
        replay_hours_per_arm=hours(sum(physical) - batch),
        long_only_hours=arms * hours(sum(fresh[2:])),
        planned_hours=total,
        update_and_replay_hours=unreserved,
        remaining_after_replay=total - unreserved,
        within_hours_at_assumed_rates=max(unreserved, total) <= limit,
        projected_concurrent_production_wall=per_arm / 3600,
        fluid_wall_with_calibration=(
            (calibration + max(1, arms / nodes) * feasible_arm) / 3600 if nodes else None
        ),
        wave_wall_with_calibration=(
            (calibration + math.ceil(arms / nodes) * feasible_arm) / 3600 if nodes else None
        ),
        # Transfer requires the same target to be crossed after 262K and by the endpoint.
        transfer_clock=(
            dict(
                after_exclusive=before,
                through_inclusive=through,
                possible_before_band_checks=before < through,
                maximum_fractional_delay_exclusive=through / before - 1,
            )
            if slots
            else None
        ),
        forecast_limits=thresholds(
            tier, packed=packed, retention=retention, reserve=reserve, other_cards=other_cards
        ),
        segments=[
            dict(
                width=z.width,
                kind=z.kind,
                steps=z.steps,
                physical_update_wall=seconds / 3600,
                min_minutes=timeout(seconds),
                min_minutes_reserve_stress=timeout(max(seconds, ideal / (1 - reserve))),
            )
            for z, seconds, ideal in zip(m, physical, fresh, strict=True)
        ],
    )

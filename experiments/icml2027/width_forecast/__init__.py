"""Offline four-reader cost sensitivity in H100-hours. No admission decisions."""

from dataclasses import dataclass
from math import ceil, floor, fsum, isfinite

from efficiency_v4.cost import CAPS, CARDS, FLOOR, ROLES, STAGES, check
from phase_cost.curve import PROBES

from .evidence import BEFORE, QUALIFIED

WORKERS = len(ROLES)
HOURS = CARDS * WORKERS / 3600
PHASES = tuple(BEFORE)
HOLD = PROBES[131072] * 60 * HOURS


@dataclass(frozen=True)
class Case:
    """Illustrative increments to saved optimizer time. All fixed costs in minutes."""

    later: float = 1
    extra: float = 0
    replay: bool = True
    startup: float = 0
    checkpoint: float = 0
    text: float = 0
    full: float = 0

    def __post_init__(self):
        check(
            type(self.replay) is bool
            and all(
                type(v) in (int, float) and isfinite(v) and v >= 0
                for v in (
                    self.later,
                    self.extra,
                    self.startup,
                    self.checkpoint,
                    self.text,
                    self.full,
                )
            )
            and self.later > 0,
            "invalid scenario",
        )


EXAMPLE = dict(extra=0.05, startup=3, checkpoint=0.5, text=1, full=5)
CASES = {
    "optimizer_only": Case(replay=False),
    "with_replay": Case(),
    "with_evaluations": Case(startup=3, checkpoint=0.5, text=1, full=5),
    "illustrative": Case(**EXAMPLE),
    "slower_later": Case(later=1.25, **EXAMPLE),
    "higher_overhead": Case(extra=0.15, startup=5, checkpoint=1, text=2, full=10),
}


def schedule():
    """Clean two-allocation stages. Cost pin 24 was reached before the first interval."""
    waves = []
    for s in STAGES[2:]:
        profile = s.start + 119
        for first, stop in ((s.start, profile), (profile + 1, s.end)):
            probe = stop == profile
            ticks = [i for i in range(first, stop) if i % 128 == 0]
            saves = sorted({stop, *ticks, *([first, first + 1] if probe else [])})
            waves.append(
                dict(
                    width=s.width,
                    phase=s.bucket,
                    first=first,
                    stop=stop,
                    probe=probe,
                    updates=stop - first + 1,
                    saves=saves,
                    text=ticks,
                    full=[s.width] + ([131072] if stop == 11650 else []),
                )
            )
    return waves


def rate_basis(matrix, obs):
    """Constant matrix rate within each reader, anchored at a single common width."""
    if obs["missing_11002"]:
        anchor, rates = 65536, obs["rates_65k"]
    else:
        anchor, rates = 131072, obs["rates_131k"]
    return {
        s.width: {a: rates[a] * matrix[anchor][a] / matrix[s.width][a] for a in ROLES}
        for s in STAGES[2:]
    }


def allowance(obs, qualification_paid):
    amount = qualification_paid
    if amount is None:
        check(
            all(d["saved"] <= HOLD / WORKERS for d in obs["interval_131k"].values()),
            "saved profile exceeds a single request, use reconciled charges",
        )
        amount = HOLD
    else:
        check(
            not obs["missing_11002"]
            and not obs["held_10882"]
            and type(amount) in (float, int)
            and isfinite(amount)
            and 0 < amount <= 7500
            and amount >= fsum(d["saved"] for d in obs["interval_131k"].values()),
            "supply all closed qualification charges only after four verified profiles",
        )
    return dict(
        finalist=CAPS["finalist"] - BEFORE["finalist"] - amount,
        reserve=CAPS["reserve"] - BEFORE["reserve"],
    )


def cost(wave, case, rates):
    """A worker takes variable/rate + fixed seconds. This is an assumption."""
    n = wave["width"]
    check(
        set(rates) == set(ROLES)
        and all(type(r) in (int, float) and isfinite(r) and r > 0 for r in rates.values()),
        "invalid rate",
    )
    harmonic = WORKERS / fsum(1 / r for r in rates.values())
    batch = 16 * n
    positions = wave["updates"] * batch
    # Two discarded trials per allocation and a slower, traced second update per profile.
    discard = (2 + 2.2 * wave["probe"]) if case.replay else 0
    variable = positions * (1 + case.extra) + batch * discard
    fixed = 60 * (
        case.startup
        + case.checkpoint * len(wave["saves"])
        + (case.text * n * len(wave["text"]) + case.full * sum(wave["full"])) / 131072
    )
    return dict(
        positions_per_reader=positions,
        harmonic_rate=harmonic,
        slowest_rate=min(rates.values()),
        variable=variable,
        fixed=fixed,
        saved=positions * HOURS / harmonic,
        paid=(variable / harmonic + fixed) * HOURS,
        worst_seconds=variable / min(rates.values()) + fixed,
    )


def reservation(wave, cost, room):
    """Mirror cycle-four-follow under explicit no-other-work and rate assumptions."""
    limit = max(0, min(2880, floor((room - 0.1) * 60 / (CARDS * WORKERS))))
    if wave["probe"]:
        minimum = minutes = PROBES[wave["width"]]
    else:
        minutes_update = cost["positions_per_reader"] / cost["slowest_rate"] / 60
        minimum = ceil(minutes_update * 1.05 + 20)
        minutes = min(limit, ceil(minutes_update * 1.45 + 45))
    allowed = 15 <= minimum <= limit
    slack = minutes * 60 - cost["fixed"]
    return dict(
        limit_minutes=limit,
        minimum_minutes=minimum,
        candidate_minutes=minutes if allowed else None,
        candidate_hours=minutes * 60 * HOURS if allowed else None,
        rate_for_fixed_minutes=cost["variable"] / slack if allowed and slack > 0 else None,
        runtime_margin_minutes=minutes - cost["worst_seconds"] / 60 if allowed else None,
    )


def scenario(waves_to_model, rates, room, ceiling, case):
    """Compute ex-post phase thresholds and ex-ante four-worker wave constraints."""
    left = room.copy()
    waves = {}
    widths = {}
    reasons = []
    elapsed = lead = 0
    for wave in waves_to_model:
        n, stop, phase = wave["width"], wave["stop"], wave["phase"]
        per_arm = {
            a: r / (case.later ** ({131072: 0, 262144: 1, 524288: 2}[n]))
            for a, r in rates[n].items()
        }
        c = cost(wave, case, per_arm)
        # Profile 11002 has already been allowed for, under one of two mutually exclusive inputs.
        if stop == QUALIFIED:
            slack = 60 * PROBES[n] - c["fixed"]
            qualification = dict(
                rate_for_probe=c["variable"] / slack if slack > 0 else None,
                modelled_paid_hours=c["paid"],
            )
            continue
        request = reservation(wave, c, left[phase])
        waves[str(stop)] = dict(
            **request,
            phase_hours_before=left[phase],
            saved=c["saved"],
            paid=c["paid"],
            worst_minutes=c["worst_seconds"] / 60,
        )
        if request["candidate_minutes"] is None:
            reasons.append(f"reservation_{stop}")
        elif request["runtime_margin_minutes"] < 0:
            reasons.append(f"duration_{stop}")
        else:
            lead = max(lead, elapsed + 60 * request["candidate_minutes"])
        # Replace each reservation by its hypothetical closure. Never subtract both.
        left[phase] -= c["paid"]
        elapsed += c["worst_seconds"]
        w = widths.setdefault(
            str(n),
            dict(
                phase=phase,
                harmonic_rate=c["harmonic_rate"],
                slowest_rate=c["slowest_rate"],
                variable=0,
                fixed=0,
                paid=0,
                saved=0,
            ),
        )
        for k in ("variable", "fixed", "paid", "saved"):
            w[k] += c[k]
    common = {}
    for phase in PHASES:
        members = [v for v in widths.values() if v["phase"] == phase]
        usable = room[phase] - fsum(v["fixed"] for v in members) * HOURS
        common[phase] = (
            fsum(v["variable"] for v in members) * HOURS / usable if usable > 0 else None
        )
    qualification["max_paid_for_finalist_budget"] = (
        CAPS["finalist"]
        - BEFORE["finalist"]
        - fsum(v["paid"] for v in widths.values() if v["phase"] == "finalist")
    )
    for name, v in widths.items():
        # Hold the other width's bill fixed. Rates are per eight-card worker.
        def threshold(available):
            usable = available - v["fixed"] * HOURS
            return v["variable"] * HOURS / usable if usable > 0 else None

        v["minimum_rate_given_peer"] = threshold(left[v["phase"]] + v["paid"])
        if name == "131072":
            v["minimum_rate_to_reserve_262"] = threshold(
                room["finalist"] - PROBES[262144] * 60 * HOURS - 0.1
            )
        del v["variable"], v["fixed"]
    saved = fsum(v["saved"] for v in widths.values())
    for phase in PHASES:
        if left[phase] < 0:
            reasons.append(f"over_{phase}")
    if ceiling is not None and ceiling + saved < FLOOR:
        reasons.append("floor_short_even_if_all_future_updates_credited")
    return dict(
        waves=waves,
        widths=widths,
        qualification_reference=qualification,
        equal_rate_minimum=common,
        phase_margin=left,
        projected_future_saved=saved,
        prior_eligible_needed=max(0.0, FLOOR - saved),
        conditional_end_eligible_ceiling=None if ceiling is None else ceiling + saved,
        model_conflicts=reasons,
        barrier_hours=elapsed / 3600,
        hours_needed_before_calendar_close=lead / 3600 if not reasons else None,
    )

"""Conditional event arithmetic for four independent eight-card readers."""

from math import ceil, floor, fsum, isclose

from phase_cost.curve import PROBES, hours
from stage_account import QUOTAS, check
from width_forecast import CARDS, CASES, FLOOR, PHASES, ROLES, cost, schedule

TRIALS = {w["stop"]: w for w in schedule()}
NEXT = dict(zip(TRIALS, list(TRIALS)[1:]))
END = max(TRIALS)
CAMPAIGN_LIMIT = sum(QUOTAS.values())
CASES_USED = ("illustrative", "slower_later", "higher_overhead")


def window(wave, rate):
    """Bounds in integer minutes for one arm, before its phase and program limits."""
    if wave["probe"]:
        fixed = PROBES[wave["width"]]
        return fixed, fixed
    minutes = wave["updates"] * 16 * wave["width"] / rate / 60
    return ceil(minutes * 1.05 + 20), ceil(minutes * 1.45 + 45)


def estimates(readers, case):
    """Only extrapolate across unmeasured doublings. Open intervals are priced in full."""
    jobs = {}
    for stop, wave in TRIALS.items():
        # Only the rate-independent work, fixed seconds and positions enter this model.
        terms = cost(wave, case, dict.fromkeys(ROLES, 1))
        for arm, source in readers.items():
            if stop <= source["step"]:
                continue
            origin = TRIALS[source["step"]]["width"]
            doublings = wave["width"].bit_length() - origin.bit_length()
            rate = source["rate"] / case.later**doublings
            lower, preferred = window(wave, rate)
            seconds = terms["variable"] / rate + terms["fixed"]
            jobs[arm, stop] = dict(
                phase=wave["phase"],
                minimum=lower,
                preferred=preferred,
                rate=rate,
                variable=terms["variable"],
                fixed=terms["fixed"],
                seconds=seconds,
                credit=hours(terms["positions_per_reader"], rate),
                charge=CARDS * seconds / 3600,
            )
    return jobs


def timeline(snapshot, jobs, *, barrier=False):
    """Replay a fixed order of hypothetical bookings, releases and closure charges."""
    paid = snapshot["charged"].copy()
    progress = {a: row["step"] for a, row in snapshot["readers"].items()}
    open_ = {}
    events = []
    now = 0
    clock = snapshot["eligible"]

    def held(phase):
        if phase == "transfer":
            return snapshot["held"][phase]  # No QR7 release time is inferred.
        return fsum(CARDS * m / 60 for _, s, m in open_.values() if TRIALS[s]["phase"] == phase)

    def campaign():
        charged, booked = fsum(paid.values()), fsum(held(k) for k in QUOTAS)
        return dict(
            campaign_charged=charged,
            campaign_booked=booked,
            campaign_room=CAMPAIGN_LIMIT - charged - booked,
        )

    def record(action, arm, stop, minutes, **extra):
        phase = TRIALS[stop]["phase"]
        events.append(
            dict(
                elapsed_min=now / 60,
                action=action,
                arm=arm,
                stop=stop,
                minutes=minutes,
                phase=phase,
                charged=paid[phase],
                booked=held(phase),
                **campaign(),
                cards=CARDS * len(open_),
                eligible=clock,
                **extra,
            )
        )

    def book(arm, stop, minutes, action):
        job = jobs[arm, stop]
        open_[arm] = (now + min(job["seconds"], minutes * 60), stop, minutes)
        variable_time = minutes * 60 - job["fixed"]
        record(
            action,
            arm,
            stop,
            minutes,
            margin_min=minutes - job["seconds"] / 60,
            expected_min=job["seconds"] / 60,
            minimum_rate=job["variable"] / variable_time if variable_time > 0 else None,
            preferred=job["preferred"],
            minimum=job["minimum"],
            rate=job["rate"],
        )

    for arm in ROLES:
        minutes = snapshot["readers"][arm]["open_minutes"]
        if minutes is not None:
            check(progress[arm] in NEXT, "request beyond last reader step")
            book(arm, NEXT[progress[arm]], minutes, "existing")
    check(
        all(isclose(held(k), h, abs_tol=1e-10) for k, h in snapshot["held"].items()),
        "inconsistent opening reservations",
    )
    # Initial reservations are simultaneous. These entries describe one snapshot.
    for entry in events:
        entry.update(
            cards=CARDS * len(open_),
            booked=held(entry["phase"]),
            **campaign(),
        )

    while min(progress.values()) < END:
        for arm in ROLES:
            step = progress[arm]
            if arm in open_ or step == END or (barrier and step > min(progress.values())):
                continue
            stop = NEXT[step]
            job = jobs[arm, stop]
            phase = job["phase"]
            phase_room = QUOTAS[phase] - paid[phase] - held(phase)
            campaign_room = campaign()["campaign_room"]
            room = min(phase_room, campaign_room)
            limit = min(2880, floor((room - 0.1) * 60 / CARDS))
            if limit < job["minimum"]:
                binding = "campaign" if campaign_room < phase_room else "phase"
                record("wait", arm, stop, 0, limit=limit, minimum=job["minimum"], binding=binding)
                continue
            check(CARDS * (len(open_) + 1) <= 32, "card cap")
            book(arm, stop, min(job["preferred"], limit), "book")
        if not open_:
            return events[-1]["binding"] + " shortfall", events
        now = min(end for end, _, _ in open_.values())
        # At a modeled timeout no bill, release or update credit can be inferred.
        for arm in ROLES:
            if arm not in open_ or open_[arm][0] != now:
                continue
            _, stop, minutes = open_[arm]
            job = jobs[arm, stop]
            if job["seconds"] > minutes * 60:
                record("timeout", arm, stop, minutes)
                return "duration shortfall", events
            del open_[arm]
            paid[job["phase"]] += job["charge"]
            clock += job["credit"]
            progress[arm] = stop
            record("close", arm, stop, minutes, charge=job["charge"], credit=job["credit"])
    return "clock shortfall" if clock < FLOOR else "complete", events


def scenario(snapshot, name):
    jobs = estimates(snapshot["readers"], CASES[name])
    # Arithmetic exposure if every remaining interval closes. Includes open work once.
    room = {}
    for phase in PHASES:
        future = fsum(j["charge"] for j in jobs.values() if j["phase"] == phase)
        room[phase] = QUOTAS[phase] - snapshot["charged"][phase] - future
    # Hold other widths fixed. Solve the phase inequality at one common worker rate.
    rates = {}
    for width in (262144, 524288):
        members = [j for (arm, stop), j in jobs.items() if TRIALS[stop]["width"] == width]
        if members:
            hours_left = room[members[0]["phase"]] + fsum(j["charge"] for j in members)
            usable = hours_left * 3600 / CARDS - fsum(j["fixed"] for j in members)
            rates[width] = fsum(j["variable"] for j in members) / usable if usable > 0 else None
    # Replace only the readers' bookings. The original diagnostic and any
    # authenticated QR7 bills are already included in charged.
    opening = fsum(snapshot["charged"].values()) + fsum(snapshot["held"].values())
    paid = fsum(snapshot["charged"].values()) + fsum(j["charge"] for j in jobs.values())
    bookings = snapshot["held"]["transfer"]
    result = dict(
        conditional_room=room,
        conditional_campaign=dict(
            charged=paid,
            booked=bookings,
            exposure=paid + bookings,
            room=CAMPAIGN_LIMIT - paid - bookings,
        ),
        minimum_phase_rate=rates,
        conditional_clock=snapshot["eligible"] + fsum(j["credit"] for j in jobs.values()),
    )
    for order in ("independent", "barrier"):
        status, events = timeline(snapshot, jobs, barrier=order == "barrier")
        minutes = events[-1]["elapsed_min"] if events else 0
        card_minutes = fsum(
            a["cards"] * (b["elapsed_min"] - a["elapsed_min"]) for a, b in zip(events, events[1:])
        )
        windows = [
            e["elapsed_min"] + e["minutes"] for e in events if e["action"] in ("existing", "book")
        ]
        result[order] = dict(
            status=status,
            events=events,
            peak_campaign=max(
                [opening] + [e["campaign_charged"] + e["campaign_booked"] for e in events]
            ),
            elapsed_min=minutes,
            latest_window_min=max(windows, default=0),
            mean_cards=card_minutes / minutes if minutes else None,
        )
    return result

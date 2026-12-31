"""Necessary conditions for the proposed fixed-condition four-reader comparison.

The arithmetic cannot authorize work, borrow capacity from another phase or
convert billed time into optimizer credit. It does not read a live ledger.
"""

from math import fsum, isfinite

from efficiency_v4.cost import CARDS, FLOOR, STAGES
from phase_cost.curve import PROBES

BUCKETS = ("screen", "finalist", "reserve")
WIDTHS = tuple(s.width for s in STAGES)
EXPOSURE = {s.width: s.positions(s.end) for s in STAGES}
ROSTER = ("P1", "P2", "D1", "D2")
SECOND_PER_HOUR = 3600


def positive(x):
    return type(x) in (int, float) and isfinite(x) and x > 0


def require(ok):
    if not ok:
        raise ValueError("inconsistent student budget")


def optimizer(width, workers, rate):
    """Each eight-card worker trains its own student, with the stated global rate."""
    require(
        width in EXPOSURE
        and type(workers) is int
        and 1 <= workers <= len(ROSTER)
        and positive(rate)
    )
    return EXPOSURE[width] * workers * CARDS / (SECOND_PER_HOUR * rate)


def frontier(room, workers=4, paid_factor=1.0):
    """Three independent phase inequalities and a single round floor.

    Rate within a phase is a position-weighted harmonic mean across widths
    and workers. Rates below the threshold cannot finish, even if no fixed
    charges apply and all requests fit. No delay earns credit.
    """
    require(
        set(room) == set(BUCKETS)
        and all(type(v) in (float, int) and isfinite(v) for v in room.values())
    )
    require(positive(paid_factor) and paid_factor >= 1)
    require(type(workers) is int and workers in (2, 4))
    units = {
        p: fsum(optimizer(s.width, workers, 1) for s in STAGES if s.bucket == p)
        for p in BUCKETS
    }
    require(sum(EXPOSURE.values()) == 10**10)
    return dict(
        workers=workers,
        assumed_charge_per_update_hour=paid_factor,
        phase_available=room,
        minimum_rates={
            p: units[p] * paid_factor / v if v > 0 else None for p, v in room.items()
        },
        maximum_round_rate=fsum(units.values()) / FLOOR,
        potential_credit_ceiling=sum(max(0, v) for v in room.values()) / paid_factor,
        floor_possible_by_capacity=all(v > 0 for v in room.values())
        and fsum(room.values()) >= paid_factor * FLOOR,
    )


def last_admission(room, workers=4, paid_factor=1.0, simultaneous=1):
    """Optimistic necessary conditions if using the existing width-probe policy.

    By the last 262K admission each enrolled student has to have finished
    its 131K stage. Ignore the charges of every earlier 262K request. Deduct
    only the final simultaneous set's fixed reservation plus the 0.1 h slack.
    A final wave of one gives a necessary bound regardless of staggering.
    """
    f = frontier(room, workers, paid_factor)
    require(type(simultaneous) is int and 1 <= simultaneous <= workers)

    def reservation(width):
        return simultaneous * PROBES[width] * CARDS / 60

    room_for_updates = room["finalist"] - (reservation(262144) + 0.1)
    return dict(
        simultaneous=simultaneous,
        first_profile_reservation=reservation(131072),
        last_profile_reservation=reservation(262144),
        initial_profile_fits=room["finalist"] >= reservation(131072) + 0.1,
        rate_131_before_final_admission=(
            paid_factor * optimizer(131072, f["workers"], 1) / room_for_updates
            if room_for_updates > 0
            else None
        ),
        room_at_524_entry=room["reserve"] - reservation(524288) - 0.1,
    )


# Widths correspond to the frozen training schedule. The final 16K update is short.
def summarize(ledger, *, forecast):
    """Use only four completed qualifications in this milestone's cost model."""
    from stage_account import calculate, PHASES, STOPS, QUOTAS

    require(set(PHASES) == set(BUCKETS) and tuple(STOPS[:2]) == (10882, 11002))
    require(all(len(v) == 2 and v[1]["billed_ms"] is not None for v in ledger.values()))
    rows, spent, held = calculate(ledger)
    require(not any(held.values()) and all(r["stop"] == 11002 for r in rows.values()))
    paid = fsum(
        records[1]["billed_ms"] * CARDS / 3600000 for records in ledger.values()
    )
    estimate = forecast(qualification_paid=paid)
    require(estimate["observations"]["missing_11002"] == [])
    initial = {p: QUOTAS[p] - spent[p] for p in BUCKETS}
    for p in ("finalist", "reserve"):
        require(abs(estimate["budget"]["conditional_room"][p] - initial[p]) < 1e-8)
    h = fsum(v["eligible"] for v in rows.values())
    result = {}
    for name, c in estimate["scenarios"].items():
        room = dict(initial, **c["phase_margin"])
        require(set(room) == set(BUCKETS))
        result[name] = dict(
            current_model_conflicts=c["model_conflicts"],
            current_projection=h + c["projected_future_saved"],
            current_meets_floor_if_realized=h + c["projected_future_saved"] >= FLOOR,
            students=frontier(room),
            students_5pct=frontier(room, paid_factor=1.05),
            staggered=last_admission(room),
            synchronous=last_admission(room, simultaneous=4),
        )
    return dict(
        through=11002,
        closed_qualification_hours=paid,
        eligible=h,
        initial_room=initial,
        forecast=estimate,
        student_scenarios=result,
    )

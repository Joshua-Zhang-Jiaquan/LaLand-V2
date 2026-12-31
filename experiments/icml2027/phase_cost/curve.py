"""Four-arm feasibility frontiers. Scheduler receipts always supersede these scenarios."""

from pathlib import Path
from math import isclose, isfinite, fsum
import json

from efficiency_v4.cost import CARDS, FLOOR, ROLES, STAGES, CAPS, check
from restart_audit import HERE, read

PINS = {
    "checked-10240.json": "eb711af849c465198d0b2c9c5aa003af62e2493bc158eba1b2f44d56d824c87f",
    "projection.json": "12bc80b4846758e57f16249c203b32dc8892f1e0f243ee16fa72cf07b4806a97",
    "reservation.json": "ce42496225e9a2c1b2a1a26e9e36704928220954e0bcdc3bd1e5f925519b5f7b",
}

# Registered maximum runtimes for an initial hardware qualification at each new width.
PROBES = {131072: 180, 262144: 300, 524288: 510}
STEPS = (11002, 11514, 11770)


def hours(positions, rate):
    check(
        type(positions) is int and positions >= 0 and 0 < rate < float("inf"),
        "invalid positions or rate",
    )
    return positions * CARDS / rate / 3600


def uniform_minimum(positions, budget, ratio):
    """Required harmonic mean per-worker rate under equal exposures."""
    check(
        0 < budget < float("inf") and 1 <= ratio < float("inf"),
        "nonpositive budget or invalid multiplier",
    )
    return hours(positions, 1) * ratio / budget


def forecast(snapshot, previous, request):
    """Treat saved continuation work as provisional. Apply the original exclusion exactly once."""
    check(
        snapshot["after"] == 9728
        and set(snapshot["readers"]) == set(ROLES)
        and set(snapshot["through"]) == set(ROLES)
        and previous["verified_at_admission"]
        == previous["forecast"]["observed_update_hours"]
        and previous["excluded_interrupted_optimizer_hours"] > 0,
        "unmatched admission reference",
    )
    enrolled = previous["verified_at_admission"]
    paid = request["cost"]
    check(
        request["step"] == 9728
        and paid["phase"] == "screen"
        and paid["maximum_added"] == 256
        and isclose(
            paid["before"]["screen"] + paid["maximum_added"],
            paid["screen_after_reservation"],
        )
        and paid["screen_after_reservation"] <= CAPS["screen"]
        and paid["campaign_limit"] == 7500
        and CARDS == 8
        and FLOOR == 500
        and len(ROLES) == 4,
        "stage accounting mismatch",
    )
    room = {k: CAPS[k] - paid["before"][k] for k in ("finalist", "reserve")}
    check(
        all(0 < room[k] <= CAPS[k] for k in room)
        and sum(room.values()) + paid["campaign_after_reservation"] <= 7500,
        "overdrawn phase",
    )
    stage = STAGES[1]
    check(
        stage.width == 65536
        and stage.end == 10882
        and all(s.positions(s.end) == 2**30 for s in STAGES[2:]),
        "changed geometry",
    )
    rates, remaining = {}, {}
    retained = []
    count = 0
    for arm in ROLES:
        rows = snapshot["readers"][arm]
        end = snapshot["through"][arm]
        check(
            rows
            and [r["receipt"]["step"] for r in rows] == list(range(9856, end + 1, 128))
            and 9728 < end <= 10882
            and rows[-1]["receipt"]["step"] == end,
            "missing or out-of-order update",
        )
        for r in rows:
            rec = r["receipt"]
            check(
                rec["arm"] == arm
                and rec["positions"] == sum(s.positions(rec["step"]) for s in STAGES)
                and r["seconds"] > 0
                and isfinite(r["seconds"])
                and isclose(
                    r["optimizer_hours"], r["seconds"] * CARDS / 3600, rel_tol=1e-10
                )
                and isclose(
                    r["positions_per_second"] * r["seconds"],
                    128 * 65536 * 16,
                    rel_tol=1e-10,
                ),
                "unmatched timing record",
            )
            count += 128
            retained.append(r["optimizer_hours"])
        rates[arm] = rows[-1]["positions_per_second"]
        remaining[arm] = hours(
            stage.positions(stage.end) - stage.positions(end), rates[arm]
        )
    saved = fsum(retained)
    check(
        isclose(saved, snapshot["optimizer_hours_saved"], rel_tol=1e-12)
        and count == snapshot["updates_saved"],
        "missing optimizer time",
    )
    before = fsum([enrolled, saved, *remaining.values()])
    jobs = len(ROLES)
    flat = fsum(hours(2**30, rate) for rate in rates.values())
    same_rate = uniform_minimum(2**30 * jobs, flat, 1)
    boundary = {}
    for factor in (1.0, 1.1, 1.25, 1.4):
        main = uniform_minimum(2**31 * jobs, room["finalist"], factor)
        tail = uniform_minimum(2**30 * jobs, room["reserve"], factor)
        table = []
        for frac in (1.0, 0.9, 0.8, 0.75, 2 / 3, 0.6, 0.5):
            charge = flat * factor / frac
            left = room["finalist"] - charge
            table.append(
                dict(
                    fraction_of_recent_rate=frac,
                    positions_per_second_131=same_rate * frac,
                    charge_131=charge,
                    remaining_for_262=left,
                    minimum_rate_262=(
                        uniform_minimum(2**30 * jobs, left, factor)
                        if left > 0
                        else None
                    ),
                    same_rate_at_both_fits=charge <= left,
                )
            )
        boundary[str(factor)] = dict(
            minimum_joint_rate_131_262=main,
            minimum_rate_524=tail,
            minimum_fraction_131_262=main / same_rate,
            equal_131_262_billed_at_65_rate=2 * flat * factor,
            scenarios=table,
        )
    reservations = {}
    for s, stop in zip(STAGES[2:], STEPS, strict=True):
        check(s.start + 119 == stop and s.width in PROBES, "unregistered qualification")
        n = s.positions(stop)
        minutes = PROBES[s.width]
        reservations[str(s.width)] = dict(
            stop=stop,
            positions_per_arm=n,
            minutes=minutes,
            max_billed_per_arm=CARDS * minutes / 60,
            max_billed_all=jobs * CARDS * minutes / 60,
            minimum_rate_if_no_overhead=n / (minutes * 60),
            phase=s.bucket,
        )
    return dict(
        version=1,
        inputs=PINS,
        seed=42,
        cards_per_worker=CARDS,
        workers=jobs,
        saved_steps=snapshot["through"],
        last128_rates=rates,
        reference_harmonic_rate=same_rate,
        admitted_hours_before_restart=enrolled,
        excluded_hours=previous["excluded_interrupted_optimizer_hours"],
        newly_saved_provisional_hours=saved,
        remaining_65_update_hours_at_reference_rates=remaining,
        after_65_if_successful=before,
        unfilled_floor_after_65=max(0, FLOOR - before),
        same_rate_end=before + 3 * flat,
        minimum_update_hours=FLOOR,
        after_65_available_budget=room,
        qualification_reservations=reservations,
        frontier_by_billed_to_optimizer_ratio=boundary,
    )


def build():
    return forecast(*(read(HERE / name, h) for name, h in PINS.items()))


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, allow_nan=False, sort_keys=True))

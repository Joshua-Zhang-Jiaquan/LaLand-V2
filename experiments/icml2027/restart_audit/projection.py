"""Recompute the admission-time sensitivity using only successfully credited allocations."""

import json
from math import fsum, isclose
from pathlib import Path

from efficiency_v4 import cost
from . import HERE, CLOCK, ARMS, STEP, read, check, file_hash
from .cause import REPORT

ADMISSION = "ce42496225e9a2c1b2a1a26e9e36704928220954e0bcdc3bd1e5f925519b5f7b"
QUALIFIED = "4b8da36b493c94696bb9fa8dfb7c61279329fca0c6bd84db4804008f9f17c12e"


def estimate(past, retained, request, before):
    check(
        request["step"] == retained["through"] == before["step"] == STEP
        and request["prior"] == REPORT
        and request["stop"] == 10882
        and past["through"] == 8954,
        "wrong checkpoint",
    )
    credits = []
    roles = {}
    for arm in ARMS:
        full = retained["measured"][arm]
        initial = past["measured"][arm]
        old = before["reader"][arm]
        check(
            isclose(
                full["credited_hours"],
                old["retained_optimizer_h"],
                rel_tol=0,
                abs_tol=1e-9,
            )
            and full["source"] == initial["source"]
            and full["release"] == initial["release"]
            and initial["positions"] == 4757120000
            and full["positions"] == 5568717824
            and 0 < initial["credited_hours"] < full["credited_hours"],
            "mismatched clocks",
        )
        credits.append(initial["credited_hours"])
        roles[arm] = dict(full, stages={int(k): v for k, v in full["stages"].items()})
    raw = cost.project(roles, STEP, billed_ratio=1.25)
    check(
        json.loads(json.dumps(raw, allow_nan=False)) == retained["sensitivity"],
        "changed profile",
    )
    credit = fsum(credits)
    skipped = raw["observed_update_hours"] - credit
    q = request["cost"]
    # Before dispatch, the issued screen reservation is the binding constraint
    # on this single allocation. Do not count the same reservation a second time.
    room = {k: cap - q["before"][k] for k, cap in cost.CAPS.items()}
    check(
        q["phase"] == "screen"
        and 0 < q["maximum_added"] <= room["screen"]
        and q["campaign_after_reservation"] < q["campaign_limit"],
        "bad reservation",
    )
    room["screen"] = q["maximum_added"]
    for a, v in roles.items():
        v["credited_hours"] = past["measured"][a]["credited_hours"]
    forecast = cost.project(roles, STEP, available=room, billed_ratio=1.25)
    baseline = forecast["scenarios"][0]
    check(
        isclose(
            baseline["projected_total_update_hours"] + skipped,
            raw["scenarios"][0]["projected_total_update_hours"],
            rel_tol=0,
            abs_tol=1e-9,
        ),
        "double-counted suspended clock",
    )
    for phase in ("finalist", "reserve"):
        check(baseline["projected_remaining_billed_hours"][phase] > 0, "missing phase")
    cap = {
        k: room[k] / baseline["projected_remaining_billed_hours"][k]
        for k in ("finalist", "reserve")
    }
    return dict(
        verified_at_admission=credit,
        excluded_interrupted_optimizer_hours=skipped,
        hypothetical_after_65k=credit + baseline["remaining_update_hours"]["screen"],
        maximum_uniform_later_time_multiplier=cap,
        same_rate_total=baseline["projected_total_update_hours"],
        minimum_uniform_later_time_multiplier=forecast[
            "unprofiled_break_even_time_factor"
        ],
        arithmetic_only=True,
        forecast=forecast,
    )


def build():
    out = estimate(
        read(HERE.parent / "efficiency_v4/through-8954.json", QUALIFIED),
        read(HERE.parent / "efficiency_v4/through-9728.json", CLOCK),
        read(HERE / "reservation.json", ADMISSION),
        read(HERE / "stopped.json", REPORT),
    )
    return dict(
        inputs=dict(
            qualification=QUALIFIED, retained=CLOCK, admission=ADMISSION, stop=REPORT
        ),
        code=[file_hash(Path(x)) for x in (__file__, cost.__file__)],
        **out,
    )


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True, indent=2, allow_nan=False))

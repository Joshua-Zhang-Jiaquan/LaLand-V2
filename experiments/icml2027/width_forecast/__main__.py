"""Compute a conditional forecast from the four public checkpoint chains."""

import argparse
from dataclasses import asdict
import json

from . import BEFORE, CAPS, CASES, FLOOR, HOLD, allowance, rate_basis, scenario, schedule
from .evidence import PINS, WORK, anchors, observations, records


def report(*, reference=False, qualification_paid=None):
    matrix, visits, excluded, historical = anchors()
    rows, pins = records(reference)
    obs = observations(rows, excluded)
    room = allowance(obs, qualification_paid)
    waves = schedule()
    rates = rate_basis(matrix, obs)
    cases = CASES.copy()
    alternatives = {}
    if obs["missing_11002"]:
        cases["constant_entry_time"] = CASES["illustrative"]
        alternatives["constant_entry_time"] = rate_basis(visits, obs)
    return dict(
        version="width-forecast-v1",
        scope="conditional after all four reach 11002, no admission or billing authority",
        inputs=dict(
            snapshots=pins,
            width_work=WORK,
            admission=PINS["reservation.json"],
            interruption=PINS["projection.json"],
        ),
        observations=obs,
        budget=dict(
            phase_caps={k: CAPS[k] for k in BEFORE},
            program_cap=7500,
            minimum_eligible=FLOOR,
            verified_at_9728_admission=historical,
            spent_before_131=BEFORE,
            assumed_profile_hold=HOLD if qualification_paid is None else None,
            supplied_closed_profile_charge=qualification_paid,
            conditional_room=room,
        ),
        waves=waves,
        reference_rates=rates,
        alternative_rates=alternatives,
        assumptions={name: asdict(case) for name, case in cases.items()},
        scenarios=(
            {}
            if obs["held_10882"]
            else {
                name: scenario(
                    waves,
                    alternatives.get(name, rates),
                    room,
                    obs["eligible_upper_bound_at_11002"],
                    case,
                )
                for name, case in cases.items()
            }
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--reference", action="store_true", help="Reproduce only the 65K reference scenario"
    )
    group.add_argument(
        "--qualification-paid-hours",
        type=float,
        help="Use reconciled H100-hours of all 131K qualification attempts in place of the hold",
    )
    args = parser.parse_args()
    try:
        result = report(reference=args.reference, qualification_paid=args.qualification_paid_hours)
    except (KeyError, ValueError, TypeError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

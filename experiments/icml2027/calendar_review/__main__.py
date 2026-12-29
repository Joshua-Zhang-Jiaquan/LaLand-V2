"""Reproduce the fixed review, or estimate the necessary rate with a different node count."""

import argparse
import json
from pathlib import Path

from .timeline import PHASE, historical, projection, thresholds

REPORT = Path(__file__).resolve().parents[3] / "results/icml2027/qualification/calendar.json"


def reference():
    rows = {}
    for tier in PHASE:
        packed, stream = historical(tier)
        rates = []
        for r in (1.0, 0.90, 0.75):
            limits = [
                thresholds(tier, packed=packed, other_cards=32 - 8 * n, retention=r)
                for n in range(1, 5)
            ]
            scenario = projection(tier, packed=packed, stream=stream, retention=r)
            rates.append(
                dict(
                    retention_per_doubling=r,
                    phase_h100_hours=scenario["planned_hours"],
                    calendar_hours_four_free_nodes=scenario["wave_wall_with_calibration"],
                    necessary_stream_by_free_nodes=[
                        x["minimum_with_fluid_schedule"] for x in limits
                    ],
                    wave_stream_by_free_nodes=[x["minimum_with_whole_waves"] for x in limits],
                )
            )
        rows[tier] = dict(flat=projection(tier, packed=packed, stream=stream), sensitivity=rates)
    return dict(
        measured=False,
        eligible_for_launch=False,
        assumption="Identical arms. Historical rate proxy. No queues. Synthetic calibration at the same rates.",
        by_tier=rows,
        transfer_clock_example=projection("1b", packed=historical("1b")[0], stream=25000.0)[
            "transfer_clock"
        ],
    )


def formatted(report):
    def display(value):
        if type(value) is float:
            return round(value, 9)
        if type(value) is list:
            return [display(v) for v in value]
        if type(value) is dict:
            return {k: display(v) for k, v in value.items()}
        return value

    return json.dumps(display(report), allow_nan=False, indent=2, sort_keys=True) + "\n"


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    cmd = parser.add_subparsers(dest="kind")
    cmd.add_parser("check")
    project = cmd.add_parser("scenario", allow_abbrev=False)
    project.add_argument("tier", choices=tuple(PHASE))
    for key in ("packed", "stream"):
        project.add_argument("--" + key, type=float, required=True)
    project.add_argument("--retention", type=float, default=1.0)
    project.add_argument("--reserve", type=float, default=0.2)
    project.add_argument("--other-cards", type=int, default=0)
    values = vars(parser.parse_args())
    name = values.pop("kind")
    if name == "scenario":
        print(
            formatted(
                dict(measured=False, eligible_for_launch=False, projection=projection(**values))
            ),
            end="",
        )
    elif name == "check":
        if REPORT.read_text() != formatted(reference()):
            raise SystemExit("changed calendar projection")
        print("Public calendar projection reproduced")
    else:
        print(formatted(reference()), end="")


if __name__ == "__main__":
    main()

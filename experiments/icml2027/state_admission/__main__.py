"""Inspect the conditional room left by the registered four-reader campaign."""

import argparse
import json
from math import ceil

from stage_outlook import CASES_USED, scenario
from stage_outlook.public import public
from stage_account import QUOTAS
from state_cost import frontier, last_admission

from . import bound, rate_floor


def report():
    snap = public()
    views = {}
    for name in CASES_USED:
        outlook = scenario(snap, name)
        room = dict(
            outlook["conditional_room"],
            screen=QUOTAS["screen"] - snap["charged"]["screen"],
        )
        results = {}
        for n in (4, 2):
            r = rate_floor(n, room["finalist"])
            best = bound(n, r) if r is not None else None
            prior = bound(n, r - 1) if r is not None and r > 1 else None
            rates = frontier(room, n)
            results[str(n)] = dict(
                rate=r,
                before_last=last_admission(room, n)["rate_131_before_final_admission"],
                average=rates["minimum_rates"]["finalist"],
                maximum_round_mean=rates["maximum_round_rate"],
                student_floor_possible_by_room=rates["floor_possible_by_capacity"],
                bound=float(best["peak"]) if best else None,
                prior_bound=float(prior["peak"]) if prior else None,
                ideal_precedence=(
                    [
                        dict(student=i + 1, stop=stop, required=float(v))
                        for i, stop, v in best["trace"]
                    ]
                    if best
                    else None
                ),
                states=best["states"] if best else None,
            )
        views[name] = dict(
            remaining=room,
            modeled_schedule=outlook["independent"]["status"],
            projected_credited_if_complete=outlook["conditional_clock"],
            sensitivity=results,
        )
    return dict(
        version=1,
        allocation=False,
        cutoff=snap["digest"],
        closures={k: r["step"] for k, r in snap["readers"].items()},
        cases=views,
    )


def value(x):
    return f"{ceil(x):,}" if x is not None else "No room"


def render(summary):
    steps = ", ".join(f"{a} {k:,}" for a, k in summary["closures"].items())
    lines = [
        "# How fast would predictive-state students have to train?",
        "",
        f"The latest closed steps in the [account](../stage_account/TABLES.md) are {steps}. The [outlook](../stage_outlook/TABLES.md) prices every remaining interval once. Any timeout makes the corresponding room estimate hypothetical. The budget calculation does not admit a job.",
        "",
        "The mean column is a lower bound on position-weighted harmonic mean speed at 131K and 262K. The 131K column allows pauses but retains the 300-minute first 262K booking. The last column bounds the **fastest required reading** across those intervals and qualifications with one uninterrupted booking per interval, ideal staggering and zero overhead. Speeds are positions/s per eight-H100 worker, rounded up. For an integer ceiling R, the bound on a continuous reading is strictly above R − 1. Room is in H100-hours.",
        "",
        "| Scenario | Modeled schedule | Finalist room | Students | Two-width mean at least | 131K mean at least | Fastest uninterrupted reading at least |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, case in summary["cases"].items():
        for n, v in case["sensitivity"].items():
            lines.append(
                f"| {name.replace('_',' ')} | {case['modeled_schedule']} | {case['remaining']['finalist']:.3f} | {n} | {value(v['average'])} | {value(v['before_last'])} | {value(v['rate'])} |"
            )
    lines.extend(
        [
            "",
            "Each student still requires 10B positions. To earn 500 aggregate optimizer H100-hours, the mean across **all five widths** can be at most 177,778 positions/s for four students or 88,889 for two, rounded to the nearest position/s. These are independent limits. Faster middle widths do not determine the overall mean.",
            "",
            "The two-student calculation is a sensitivity check. The registered comparison has four students. See the [derivation and qualifications](README.md) and [numerical replay](frontier.json).",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--markdown", action="store_true")
    payload = report()
    if p.parse_args().markdown:
        print(render(payload), end="")
    else:
        print(json.dumps(payload, indent=2, allow_nan=False))

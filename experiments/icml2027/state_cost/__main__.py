"""Read the verified cycle-four ledger through 11,002 and format a sensitivity table."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
from math import ceil

from width_forecast.__main__ import report
from . import summarize, require

HERE = Path(__file__).resolve().parent


def freeze(items):
    # Later attempts cannot alter the historical phase arithmetic.
    chosen = {arm: batch[:2] for arm, batch in items.items()}
    require(all(len(v) == 2 and v[-1]["through"] == 11002 for v in chosen.values()))
    return chosen


def digest(items):
    return sha256(
        json.dumps(
            items, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def make():
    selected = freeze(
        json.loads((HERE.parent / "stage_account/evidence.json").read_bytes())
    )
    return dict(ledger=digest(selected), **summarize(selected, forecast=report))


def rate(value):
    return "No room" if value is None else f"{ceil(value):,}"


def render(v):
    rows = [
        "# Conditional capacity after cycle four",
        "",
        f"This projection starts at step 11,002. Completed qualifications at 131K cost {v['closed_qualification_hours']:.3f} H100-hours across all four readers. At that point the round had earned {v['eligible']:.3f} optimizer H100-hours. Later reservations and charges are outside this historical snapshot.",
        "",
        "## Current round",
        "",
        "These [scenarios](../width_forecast/README.md) extrapolate the measured 131K training rates. Each assumes all subsequent optimizer updates succeed. A conflict in a scenario means the downstream values are hypothetical.",
        "",
        "| Scenario | Projected eligible hours | Finalist room after 262K | Reserve room after 524K | Conflicts |",
        "|---|---:|---:|---:|---|",
    ]
    records = v["student_scenarios"]
    for name, d in records.items():
        room = d["students"]["phase_available"]
        status = ", ".join(d["current_model_conflicts"]) or "None projected"
        rows.append(
            f"| {name} | {d['current_projection']:.2f} | {room['finalist']:.2f} | {room['reserve']:.2f} | {status} |"
        )
    rows += [
        "",
        "## What four fresh 10B students would require",
        "",
        "Rates in positions/s per eight-card worker, rounded up. Minimum rates assume zero other charges. The last two columns also require enough room to reserve a 262K qualification after all four 131K stages finish. They ignore all earlier 262K charges. Even this optimistic calculation can rule out a schedule.",
        "",
        "| Current scenario | 16K and 65K | 131K and 262K | 524K | 131K before last 262K admission | 131K before four simultaneous 262K requests |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, d in records.items():
        limits = d["students"]["minimum_rates"]
        cols = [limits[p] for p in ("screen", "finalist", "reserve")]
        cols.extend(
            d[k]["rate_131_before_final_admission"]
            for k in ("staggered", "synchronous")
        )
        rows.append("| " + name + " | " + " | ".join(map(rate, cols)) + " |")
    rows += [
        "",
        "[Assumptions and decision limits](README.md) · [Checked inputs](estimate.json) · [Latest actual accounting](../stage_account/TABLES.md)",
        "",
    ]
    return "\n".join(rows)


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--markdown", action="store_true")
    args = cli.parse_args()
    output = make()
    if args.markdown:
        require(
            json.loads((HERE / "estimate.json").read_bytes())
            == json.loads(json.dumps(output))
        )
        print(render(output), end="")
    else:
        print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))

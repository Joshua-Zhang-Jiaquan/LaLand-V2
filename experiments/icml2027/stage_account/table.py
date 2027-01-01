"""Render case-free accounting, including conservative charges on open requests."""

import argparse
import json
from pathlib import Path
from . import ROOT, ARMS, QUOTAS, calculate, check, read, collect


def render(items):
    rows, spent, held = calculate(items)
    h = sum(r["eligible"] for r in rows.values())
    lost = sum(r["excluded"] for r in rows.values())
    print("# Closed optimizer work and campaign charges")
    print()
    print(
        f"**{h:,.4f} of 500 H100-hours** qualify from completed allocations. "
        f"Another {lost:,.4f} saved optimizer hours came from interrupted attempts "
        "and are excluded from that floor. Open attempts receive zero credit here. "
        "The floor by itself cannot establish effectiveness."
    )
    print()
    print(
        "| Reader | Last eligible step | Credited hours | Excluded saved hours | Open through step | Reserved hours |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    cuts = []
    for arm in ARMS:
        entry = rows[arm]
        last = items[arm][-1]
        open_ = last["billed_ms"] is None
        cuts.append(str(len(items[arm]) + 4 - int(open_)) + ("+" if open_ else ""))
        n = entry["stop"]
        pending = f"{last['through']:,}" if open_ else "—"
        room = last["minutes"] * 8 / 60 if open_ else 0
        print(
            f"| {arm} | [{n:,}](../boundary_snapshot/evidence/{arm}-{n}.json) | "
            f"{entry['eligible']:.4f} | {entry['excluded']:.4f} | {pending} | {room:.4f} |"
        )
    print()
    print(
        "These steps only include eligible time after closure. "
        "A reader can have a newer checkpoint in the [training inventory](../restart_audit/CONTINUATION.md)."
    )
    print()
    print("## Phase accounting before QR7 transfer reservations")
    print()
    print(
        "| Phase | Charged | Full open reservations | Limit | Room after reservations |"
    )
    print("|---|---:|---:|---:|---:|")
    for phase, limit in QUOTAS.items():
        x, y = spent[phase], held[phase]
        print(f"| {phase} | {x:.4f} | {y:.4f} | {limit:,} | {limit-x-y:.4f} |")
    x, y = sum(spent.values()), sum(held.values())
    print(
        f"| **Campaign** | **{x:.4f}** | **{y:.4f}** | **7,500** | **{7500-x-y:.4f}** |"
    )
    print()
    print(
        "Charges include the [six closed diagnostics](../commitment_review/README.md) and "
        "time spent on evaluation and failed work. Open requests reserve their full duration. "
        "This cut excludes the four QR7 transfer holds. "
        "See the [combined account](../qr7_account/TABLES.md) for remaining room. "
        "The [evidence](evidence.json) records the attempt cutoffs for this snapshot."
    )
    print()
    print("Private reconstruction arguments are `--cutoffs " + " ".join(cuts) + "`.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--ledger-parent", type=Path)
    p.add_argument("--cutoffs", nargs=4)
    args = p.parse_args()
    check(
        bool(args.ledger_parent) == bool(args.cutoffs),
        "both private arguments required",
    )
    if args.cutoffs:
        print(
            json.dumps(
                collect(args.ledger_parent.resolve(strict=True), args.cutoffs),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
    else:
        render(read(ROOT / "stage_account/evidence.json"))

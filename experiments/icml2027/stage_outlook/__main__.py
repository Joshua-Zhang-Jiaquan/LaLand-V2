"""Print a compact public table or the underlying event arithmetic."""

import argparse
import json
from datetime import datetime, timezone
from math import fsum

from stage_account import QUOTAS

from . import CASES_USED, FLOOR, NEXT, PHASES, ROLES, TRIALS, scenario
from .public import public


def render(snap, cases):
    print("# What could constrain the last two widths?\n")
    committed = sum(r["open_minutes"] is not None for r in snap["readers"].values()) * 8
    print(
        f"Closed allocations contribute {snap['eligible']:.2f} of 500 qualifying H100-hours. "
        f"The clock excludes {snap['excluded']:.2f} from interrupted saves. Reader requests commit "
        f"{committed} of their original 32 cards at these cutoffs. All costs are H100-hours.\n"
    )
    if "qr7" in snap:
        extra = snap["qr7"]
        cutoff = datetime.fromtimestamp(extra["cutoff_ms"] / 1000, timezone.utc)
        print(
            f"The [combined account](../qr7_account/TABLES.md) carries "
            f"{extra['open_qr7_cards']} separately authorized QR7 cards in transfer "
            f"at the {cutoff:%Y-%m-%d %H:%M:%S} UTC external cutoff. "
            "Unresolved bookings reduce campaign room throughout the projection. "
            "They contribute no reader occupancy or optimizer credit.\n"
        )
        if extra["late"] or extra["unresolved_at_expiry"]:
            print(
                f"QR7 has {extra['late']} late closures and {extra['unresolved_at_expiry']} "
                "unresolved requests at expiry. Separate review is required.\n"
            )
    print("| Reader | Last close | Rate source | Positions/s | Open stop | Minutes |")
    print("|---|---:|---|---:|---:|---:|")
    for arm in ROLES:
        row = snap["readers"][arm]
        n, minutes = row["step"], row["open_minutes"]
        source = "100 after warmup" if TRIALS[n]["probe"] else "Full tail"
        successor = f"{NEXT[n]:,}" if minutes else "—"
        print(f"| {arm} | {n:,} | {source} | {row['rate']:,.0f} | {successor} | {minutes or '—'} |")
    print("\n| Phase | Charged | Booked | Remaining |")
    print("|---|---:|---:|---:|")
    for phase in (*PHASES, "transfer", "campaign"):
        if phase == "campaign":
            paid, held, cap = (fsum(m.values()) for m in (snap["charged"], snap["held"], QUOTAS))
        else:
            paid, held, cap = snap["charged"][phase], snap["held"][phase], QUOTAS[phase]
        print(f"| {phase} | {paid:.2f} | {held:.2f} | {cap-paid-held:.2f} |")
    print("\n## If every remaining interval closes cleanly\n")
    print(
        "Modeled charges include earlier bills and one estimate for each remaining reader interval. "
        "Campaign exposure adds the outstanding transfer reservations. A timeout makes completion "
        "hypothetical. Rate floors give the common positions/s required per worker to fit the phase, "
        "holding other widths fixed.\n"
    )
    print(
        "| Case | Finalist left | Reserve left | Campaign charges | Campaign exposure | Campaign left | Optimizer clock | 262K rate floor | 524K rate floor |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, case in cases.items():
        room = case["conditional_room"]
        campaign = case["conditional_campaign"]
        rates = {
            n: f"{r:,.0f}" if r else "unreachable" for n, r in case["minimum_phase_rate"].items()
        }
        print(
            f"| {name} | {room['finalist']:.2f} | {room['reserve']:.2f} | "
            f"{campaign['charged']:.2f} | {campaign['exposure']:.2f} | {campaign['room']:.2f} | "
            f"{case['conditional_clock']:.2f} "
            f"| {rates.get(262144,'—')} | {rates.get(524288,'—')} |"
        )
    print("\n## Modeled event order\n")
    print(
        "Each peak includes full bookings and prior charges. Mean cards is the time-weighted count of reader cards through "
        "the first conflict or completion. End and latest window are hours from a common fresh start "
        "with no queue or review delay. A shortfall leaves the affected request unresolved.\n"
    )
    print(
        "| Case | Order | Peak finalist | Peak reserve | Peak campaign | Mean cards | End | Latest window | 500 reached | Outcome |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---|---|")
    for name, case in cases.items():
        for order in ("independent", "barrier"):
            run = case[order]
            events = run["events"]
            peaks = [
                max(
                    [snap["charged"][p] + snap["held"][p]]
                    + [e["charged"] + e["booked"] for e in events if e["phase"] == p]
                )
                for p in PHASES
            ]
            crossing = (
                "already"
                if snap["eligible"] >= FLOOR
                else next(
                    (f"{e['arm']} {e['stop']:,}" for e in events if e["eligible"] >= FLOOR), "—"
                )
            )
            status = run["status"]
            if status in ("duration shortfall", "phase shortfall", "campaign shortfall"):
                last = events[-1]
                status += f" {last['arm']} {last['stop']:,}"
            mean = "—" if run["mean_cards"] is None else f"{run['mean_cards']:.1f}"
            print(
                f"| {name} | {order} | {peaks[0]:.2f} | {peaks[1]:.2f} | {run['peak_campaign']:.2f} | {mean} | "
                f"{run['elapsed_min']/60:.2f} | {run['latest_window_min']/60:.2f} | {crossing} | {status} |"
            )
    print("\n## Independent order by stop\n")
    if all(row["step"] == max(TRIALS) for row in snap["readers"].values()):
        print("No reader intervals remain. Any unresolved transfer bookings stay reserved.")
        print(f"\n[Assumptions and reproduction](README.md) · Public cut `{snap['digest']}`")
        return
    print(
        "Wait counts distinct readers delayed for budget room. Shortened counts windows below "
        "the preferred length. Margin is the smallest requested minus modeled duration in minutes. "
        "Required rate is the highest individual minimum for the modeled windows.\n"
    )
    print("| Case | Stop | Readers | Wait | Shortened | Minutes | Margin | Required rate |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, case in cases.items():
        for stop in TRIALS:
            events = [e for e in case["independent"]["events"] if e["stop"] == stop]
            books = [e for e in events if "margin_min" in e]
            waits = len({e["arm"] for e in events if e["action"] == "wait"})
            if not books:
                if waits:
                    print(f"| {name} | {stop:,} | 0 | {waits} | 0 | — | — | — |")
                continue
            shortened = sum(e["minutes"] < e["preferred"] for e in books)
            minutes = [e["minutes"] for e in books]
            span = (
                str(min(minutes))
                if min(minutes) == max(minutes)
                else f"{min(minutes)}–{max(minutes)}"
            )
            margin = min(e["margin_min"] for e in books)
            rates = [e["minimum_rate"] for e in books]
            rate = f"{max(rates):,.0f}" if None not in rates else "unreachable"
            print(
                f"| {name} | {stop:,} | {len(books)} | {waits} | {shortened} | {span} | {margin:+.1f} | {rate} |"
            )
    print(f"\n[Assumptions and reproduction](README.md) · Public cut `{snap['digest']}`")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--events", action="store_true", help="print every modeled booking and closure"
    )
    args = parser.parse_args()
    s = public()
    values = {name: scenario(s, name) for name in CASES_USED}
    if args.events:
        print(json.dumps(dict(snapshot=s, cases=values), allow_nan=False, sort_keys=True))
    else:
        render(s, values)

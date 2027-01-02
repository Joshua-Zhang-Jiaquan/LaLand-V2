"""Render a cumulative public accounting snapshot from terminal bills."""

from argparse import ArgumentParser
from pathlib import Path

from diagnostic_account.__main__ import duration
from . import account


def _status(r):
    if r["arithmetic_sha256"] is None:
        return "No arithmetic result accompanies this closure. Timing remains unverified."
    s = (f"Arithmetic passed {r['passed_checks']}/5 comparisons with "
         f"{r['exact_checks']}/5 exact.")
    if not r["public_arithmetic_ok"]:
        return s + " Matched arithmetic within the booking limits is unverified."
    if len(r["entries"]) == 1:
        return s + " The historical comparison passed. Only the numerical charge is present."
    if r["timing_sha256"] is None:
        return s + " Both bills are present. There is no verified rate result."
    if not r["public_timing_ok"]:
        return s + " The timing, trajectory or allocation checks failed."
    return s + " Both public trajectory comparisons and terminal cost checks passed."


def render(report):
    r = report
    lines = [
        "# Generated D2 clock charges", "", _status(r), "",
        f"Nine prior charges total {duration(r['prior_charge_ms'])} of H100 time. "
        f"These closures add {duration(r['charge_ms'])}, giving "
        f"**{duration(r['diagnostic_chain_ms'])}** in total. Each attempt uses eight "
        "original H100s at priority 4 with zero training credit.", "",
        "Times use hours, minutes, seconds and milliseconds. Limits and bills use wall "
        "time. Costs, bookings and balances use H100 time.", "",
        "| Study | Status | Limit | Bill | Overrun | Cost | Capacity | Budget |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in r["entries"]:
        times = [duration(row[k]) for k in ("limit_ms", "billed_ms", "overrun_ms", "charge_ms")]
        flags = ["within" if row[k] else "**outside**" for k in ("capacity_ok", "budget_ok")]
        lines.append("| " + " | ".join([row["study"], row["status"], *times, *flags]) + " |")
    lines += [
        "", "The smaller balance limits each reservation. Its terminal bill replaces the hold.", "",
        "| Study | Booking | Room at booking | Room after bill |",
        "|---|---:|---:|---:|",
    ]
    for row in r["entries"]:
        values = [duration(row[k]) for k in ("booked_ms", "room_at_booking_ms", "room_after_ms")]
        lines.append("| " + " | ".join([row["study"], *values]) + " |")
    lines += [
        "", f"Diagnosis is included in the campaign. The transfer hold covers {r['qr7_cards']} "
        "QR7 cards once. This snapshot excludes pending probes and later activity.", "",
        "| Scope | Opening paid | Paid after | QR7 held | Limit | Room |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("diagnose", "campaign"):
        keys = ("prior_paid", "paid", "qr7_hold", "limit", "room")
        lines.append("| " + " | ".join([name, *(duration(r[name][k]) for k in keys)]) + " |")
    if r["bookings"]:
        lines += [
            "", "## Conditional student bookings", "",
            "Fix only D2 at 131K to each generated synchronized observation. Other columns "
            "show required positions/s per eight-card worker for the remaining 131K and "
            "262K stages under the [historical and illustrative assumptions](../state_history/README.md). "
            "The three-student proposal omits D1 and needs a separate review.", "",
            "| Reference | D2 | Historical 3 | Historical 4 | Illustrative 3 | Illustrative 4 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, v in r["bookings"].items():
            cells = [v[c][n] for c in ("Historical", "Illustrative") for n in ("3", "4")]
            values = ["No fit" if x is None else f"{x:,}" for x in cells]
            lines.append("| " + " | ".join([name, f"{v['positions_per_second']:,.3f}", *values])
                         + " |")
    lines += [
        "", "The host must verify the private receipts, common worker release, actual capacity "
        "and all remaining gates. This ledger grants no launch authority.", "",
        "## Commitments", "",
        f"- Combined source `{r['prior_commit']}`",
        f"- Combined release `{r['prior_release']}`",
    ]
    for k, h in r["specs"].items():
        lines.append(f"- Clock {k} specification `{h}`")
    for label, key in (("Stage history", "stage"), ("Combined bill", "prior_input"),
                       ("Combined arithmetic", "prior_arithmetic"),
                       ("Combined timing", "prior_timing"), ("Combined agreement", "prior_matches"),
                       ("Design", "design"), ("Clock bill", "input"), ("Arithmetic", "arithmetic"),
                       ("Timing", "timing"), ("Agreement", "matches")):
        value = r[key + "_sha256"]
        if value:
            lines.append(f"- {label} `{value}`")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    for k in ("prior", "arithmetic", "matches", "timing"):
        parser.add_argument("--" + k, type=Path, required=k == "prior")
        parser.add_argument("--" + k + "-sha256", required=k == "prior")
    print(render(account(**vars(parser.parse_args(argv)))), end="")


if __name__ == "__main__":
    main()

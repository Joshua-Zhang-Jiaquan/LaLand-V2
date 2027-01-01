"""Check one pinned terminal charge and print a public Markdown ledger."""

from argparse import ArgumentParser
from pathlib import Path

from diagnostic_account.__main__ import duration
from . import INVOICES, account


def render(report):
    event, = report["entries"]
    decision = report["decision"]
    if not event["success_in_limit"]:
        result = "This closure requires review. The full cost stands and no choice carries forward."
    elif decision is None:
        result = "The bill has no accompanying verified component summary."
    else:
        result = (f"The comparison rule selects **{decision['teacher']}** for the teacher "
                  f"and **{decision['decoder']}** for the decoder. "
                  if decision["integration_candidate"] else
                  "Keep the native teacher and graph decoder. Neither change passed.")
        if decision["integration_candidate"]:
            result += "A new integrated comparison is required to measure the training rate."
    clocks = ("limit_ms", "billed_ms", "overrun_ms", "charge_ms")
    cells = [event["status"], *(duration(event[key]) for key in clocks)]
    cells.extend("within" if event[k] else "**outside**" for k in ("capacity_ok", "budget_ok"))
    lines = [
        "# Generated D2 component charges", "", result, "",
        f"The prior integrated 131K trial had a synchronized upper estimate of "
        f"{report['synchronized_upper']:,.2f} positions/s, below {report['threshold']:,}. "
        "Isolated component times cannot establish a new rate.", "",
        f"This diagnostic uses eight original H100s at priority {report['priority']} "
        "and earns zero training credit. Times use hours, minutes, seconds and milliseconds.", "",
        "| Status | Wall limit | Billed wall | Overrun | H100 time | Capacity | Budget |",
        "|---|---:|---:|---:|---:|---|---|",
        "| " + " | ".join(cells) + " |", "",
        f"The 20-minute booking held exactly 8/3 H100-hours ({duration(event['booked_ms'])}). "
        "The terminal charge replaces that reservation. The tighter budget left "
        f"{duration(event['room_at_booking_ms'])} at booking and "
        f"{duration(event['room_after_ms'])} after billing.", "",
        f"The six preceding bills total {duration(report['prior_charge_ms'])} of H100 time, "
        "including the first failed numerical comparison. All seven total "
        f"**{duration(report['diagnostic_chain_ms'])}**. The campaign includes diagnosis "
        f"and keeps the transfer hold for {report['qr7_cards']} QR7 cards.", "",
        "| Scope | Opening paid | Paid after | QR7 held | Limit | Room |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("diagnose", "campaign"):
        pool = report[name]
        amounts = (duration(pool[k]) for k in ("prior_paid", "paid", "qr7_hold", "limit", "room"))
        lines.append("| " + " | ".join([name, *amounts]) + " |")
    lines += [
        "",
        "The public ledger checks arithmetic and supplied commitments. Worker authentication, "
        "live capacity and permission to run require a separate review.", "",
        "## SHA-256 commitments", "",
        f"- Reader evidence `{report['stage_sha256']}`",
        *(f"- {name} `{digest}`" for name, digest in INVOICES),
        f"- Graph arithmetic `{report['arithmetic_sha256']}`",
        f"- Graph timing `{report['timing_sha256']}`",
        f"- Graph matches `{report['matches_sha256']}`",
        f"- Component invoice `{report['input_sha256']}`",
    ]
    if report["summary_sha256"]:
        lines.append(f"- Component summary `{report['summary_sha256']}`")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--summary-sha256")
    print(render(account(**vars(parser.parse_args(argv)))), end="")


if __name__ == "__main__":
    main()

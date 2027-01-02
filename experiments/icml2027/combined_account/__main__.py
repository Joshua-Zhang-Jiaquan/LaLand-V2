"""Print a compact public Markdown account of verified combined diagnostic bills."""

from argparse import ArgumentParser
from pathlib import Path

from diagnostic_account.__main__ import duration
from . import account


def _checks(report):
    if report["exact_checks"] is None:
        return "No arithmetic result accompanies this bill. Timing remains unverified."
    status = "matched" if report["prior_observations_match"] else "**differed from**"
    lines = [
        f"Arithmetic passed {report['passed_checks']}/5 comparisons and reproduced "
        f"{report['exact_checks']}/5 exactly. Generated inputs and metrics {status} "
        "the earlier graph candidate."
    ]
    if not report["public_arithmetic_ok"]:
        lines.append("The public arithmetic checks or the billing conditions failed.")
    elif len(report["entries"]) == 1:
        lines.append("Only the arithmetic allocation has a terminal bill here.")
    elif report["timing"] is None:
        lines.append("The timing allocation has a bill without a verified timing result.")
    else:
        t = report["timing"]
        if not report["entries"][1]["success_in_limit"]:
            lines.append("The timing allocation requires separate review.")
        elif t["usable_for_feasibility"]:
            lines.append("The timing envelope passed the capacity and two-update checks.")
        else:
            lines.append("The timing envelope failed a capacity or two-update check.")
    return " ".join(lines)


def render(report):
    lines = [
        "# Combined D2 diagnostic charges", "", _checks(report), "",
        f"The seven previous bills used {duration(report['prior_charge_ms'])} of H100 time. "
        f"This series adds **{duration(report['charge_ms'])}** for a cumulative "
        f"{duration(report['diagnostic_chain_ms'])}. Each allocation uses eight original "
        f"H100s at priority {report['priority']} and earns zero training credit.", "",
        "Times use hours, minutes, seconds and milliseconds. Wall limits and bills refer "
        "to one node. Costs and balances use H100 time.", "",
        "| Study | Status | Wall limit | Billed wall | Overrun | H100 cost | Capacity | Budget |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in report["entries"]:
        times = (duration(row[k]) for k in ("limit_ms", "billed_ms", "overrun_ms", "charge_ms"))
        flags = ("within" if row[k] else "**outside**" for k in ("capacity_ok", "budget_ok"))
        lines.append("| " + " | ".join([row["study"], row["status"], *times, *flags]) + " |")
    lines += [
        "", "The tighter budget determines room. Each actual bill replaces its own reservation "
        "before any later booking.", "",
        "| Study | H100 booking | Room at booking | Room after bill |",
        "|---|---:|---:|---:|",
    ]
    for row in report["entries"]:
        cells = (duration(row[k]) for k in ("booked_ms", "room_at_booking_ms", "room_after_ms"))
        lines.append("| " + " | ".join([row["study"], *cells]) + " |")
    lines += [
        "", f"The campaign includes diagnosis and retains the transfer hold for "
        f"{report['qr7_cards']} QR7 cards.", "",
        "| Scope | Opening paid | Paid after | QR7 held | Limit | Room |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("diagnose", "campaign"):
        fields = ("prior_paid", "paid", "qr7_hold", "limit", "room")
        lines.append("| " + " | ".join([name, *(duration(report[name][k]) for k in fields)]) + " |")
    lines += [
        "", "Reviewers still need the private receipt links, identical release and full "
        "state and timing comparisons. This ledger grants no authority to run work.", "",
        "## SHA-256 commitments", "",
    ]
    for label, key in (("Reader history", "stage"), ("Previous invoice", "prior_input"),
                       ("Component result", "components"), ("Prior arithmetic", "prior_arithmetic"),
                       ("Design", "design"), ("Combined invoice", "input"),
                       ("Arithmetic", "arithmetic"), ("Timing", "timing")):
        h = report[key + "_sha256"]
        if h:
            lines.append(f"- {label} `{h}`")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    for option in ("arithmetic", "timing"):
        parser.add_argument("--" + option, type=Path)
        parser.add_argument("--" + option + "-sha256")
    print(render(account(**vars(parser.parse_args(argv)))), end="")


if __name__ == "__main__":
    main()

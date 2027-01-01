"""Verify the cumulative graph invoice and print the Markdown account."""

from argparse import ArgumentParser
from pathlib import Path

from diagnostic_account.__main__ import duration
from . import account


def render(report):
    if report["passed_checks"] is None:
        finding = "No verified graph arithmetic projection accompanies this bill."
    else:
        match = "matched" if report["prior_observations_match"] else "**differed from**"
        finding = (
            f"Graph arithmetic passed {report['passed_checks']}/5 checks. "
            f"{report['exact_checks']}/5 were exact. Public inputs and metrics "
            f"{match} the earlier state_device results."
        )
    lines = [
        "# Generated D2 decoder replay charges", "", finding, "",
        f"The graph series adds **{duration(report['charge_ms'])}** of H100 time. "
        "Each attempt uses eight H100s and earns zero training credit. "
        "Durations use hours, minutes, seconds and milliseconds.",
        "",
        "| Study | Status | Wall limit | Billed wall | Overrun | H100 cost | Capacity | Budget |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in report["entries"]:
        times = [duration(row[k]) for k in ("limit_ms", "billed_ms", "overrun_ms", "charge_ms")]
        flags = ["within" if row[k] else "**outside**" for k in ("capacity_ok", "budget_ok")]
        lines.append("| " + " | ".join([row["study"], row["status"], *times, *flags]) + " |")
    lines += [
        "",
        "Room uses the tighter of the diagnosis and campaign limits. Each terminal bill "
        "replaces its reservation before the next booking.",
        "",
        "| Study | H100 booking | Room at booking | Room after bill |",
        "|---|---:|---:|---:|",
    ]
    for row in report["entries"]:
        cells = [duration(row[k]) for k in ("booked_ms", "room_at_booking_ms", "room_after_ms")]
        lines.append("| " + " | ".join([row["study"], *cells]) + " |")
    lines += [
        "",
        "Opening paid includes all four earlier invoices. The campaign includes diagnosis "
        f"and retains the transfer hold for {report['qr7_cards']} QR7 cards.",
        "",
        "| Scope | Opening paid | Paid after | QR7 held | Limit | Room |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("diagnose", "campaign"):
        fields = ("prior_paid", "paid", "qr7_hold", "limit", "room")
        cells = [duration(report[name][k]) for k in fields]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    lines += [
        "",
        "This public account cannot verify private state equality, authenticate a worker "
        "or authorize an allocation.",
        "",
        f"Reader evidence SHA-256 `{report['stage_sha256']}`",
        f"Component invoice SHA-256 `{report['prior_input_sha256']}`",
        f"Component results SHA-256 `{report['components_sha256']}`",
        f"Graph invoices SHA-256 `{report['input_sha256']}`",
    ]
    if report["arithmetic_sha256"]:
        lines.append(f"Graph arithmetic SHA-256 `{report['arithmetic_sha256']}`")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--arithmetic", type=Path)
    parser.add_argument("--arithmetic-sha256")
    print(render(account(**vars(parser.parse_args(argv)))), end="")


if __name__ == "__main__":
    main()

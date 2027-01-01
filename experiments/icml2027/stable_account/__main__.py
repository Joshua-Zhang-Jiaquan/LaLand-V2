"""Render checked terminal charges on stdout."""

from argparse import ArgumentParser
from pathlib import Path

from diagnostic_account.__main__ import duration
from . import POOLS, account


def render(report):
    passed = report["passed_checks"]
    verdict = "unverified" if passed is None else f"{passed}/5"
    lines = [
        "# D2 diagnostic costs after the failed comparison",
        "",
        f"The opening balances include {duration(report['prior_charge_ms'])} of H100 time "
        f"from the first comparison. It passed {report['prior_passed_checks']}/5 checks. "
        f"The new comparison is **{verdict}**. Each study uses eight H100s "
        "and earns zero training credit.",
        "",
        "| Study | Scheduler status | Limit | Billed wall | Overrun | H100 time | Capacity | Budget |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in report["entries"]:
        times = [duration(row[k]) for k in ("limit_ms", "billed_ms", "overrun_ms", "charge_ms")]
        flags = ["within" if row[k] else "**outside**" for k in ("capacity_ok", "budget_ok")]
        lines.append("| " + " | ".join([row["study"], row["status"], *times, *flags]) + " |")
    lines += [
        "",
        f"The campaign includes the {duration(report['charge_ms'])} charged to diagnosis here. "
        f"The transfer hold covers all {report['qr7_cards']} QR7 cards. Durations use hours, "
        "minutes, seconds and milliseconds.",
        "",
        "| Scope | Opening paid | Paid after | QR7 held | Limit | Room |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in POOLS:
        amounts = ("prior_paid", "paid", "qr7_hold", "limit", "room")
        lines.append("| " + " | ".join([key, *(duration(report[key][k]) for k in amounts)]) + " |")
    lines += [
        "",
        "Budget checks include the booking limit and actual bill. A reviewer must match "
        "the release and receipts separately. This table grants no authority to run work.",
        "",
        f"Reader evidence SHA-256 `{report['stage_sha256']}`",
        f"Previous export SHA-256 `{report['prior_input_sha256']}`",
        f"Previous numerical SHA-256 `{report['prior_arithmetic_sha256']}`",
        f"New export SHA-256 `{report['input_sha256']}`",
    ]
    if report["arithmetic_sha256"]:
        lines.append(f"New numerical SHA-256 `{report['arithmetic_sha256']}`")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--arithmetic", type=Path)
    parser.add_argument("--arithmetic-sha256")
    args = parser.parse_args()
    print(render(account(**vars(args))), end="")

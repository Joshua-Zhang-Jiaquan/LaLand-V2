"""Print a checked public ledger on stdout."""

from argparse import ArgumentParser
from pathlib import Path

from diagnostic_account.__main__ import duration
from . import account


def render(report):
    lines = [
        "# Generated D2 component costs",
        "",
        f"The strict numerical comparison passed {report['passed_checks']}/5 checks. "
        "The synchronized 95% upper endpoint at 131,072 positions was "
        f"{report['synchronized_upper']:,} positions/s, below {report['threshold']:,}. "
        "Each allocation used eight H100s and earns zero training credit.",
        "",
        f"Opening paid includes {duration(report['failed_charge_ms'])} of H100 time "
        "from the failed first comparison and "
        f"{duration(report['prior_charge_ms'])} from the two strict studies. "
        "Only the components row adds a bill. Decoder and vocabulary share that allocation.",
        "",
        "| Study | Status | Limit | Billed wall | Overrun | H100 time | Capacity | Budget |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in report["prior_entries"] + report["entries"]:
        times = [duration(row[k]) for k in ("limit_ms", "billed_ms", "overrun_ms", "charge_ms")]
        flags = ["within" if row[k] else "**outside**" for k in ("capacity_ok", "budget_ok")]
        lines.append("| " + " | ".join([row["study"], row["status"], *times, *flags]) + " |")
    lines += [
        "",
        "All durations use hours, minutes, seconds and milliseconds. The campaign includes "
        f"diagnosis and retains the transfer reservation for {report['qr7_cards']} QR7 cards.",
        "",
        "| Scope | Opening paid | Paid after | QR7 held | Limit | Room |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in ("diagnose", "campaign"):
        amounts = ("prior_paid", "paid", "qr7_hold", "limit", "room")
        lines.append("| " + " | ".join([key, *(duration(report[key][k]) for k in amounts)]) + " |")
    lines += [
        "",
        "Budget checks cover both the reservation and the full bill. Capacity assumes the "
        "retained QR7 holds. This ledger grants no authority to run work.",
        "",
        f"Reader evidence SHA-256 `{report['stage_sha256']}`",
        f"Strict invoices SHA-256 `{report['prior_input_sha256']}`",
        f"Arithmetic SHA-256 `{report['arithmetic_sha256']}`",
        f"Timing SHA-256 `{report['timing_sha256']}`",
        f"Component invoice SHA-256 `{report['input_sha256']}`",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    for name in ("predecessor", "arithmetic", "timing"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    print(render(account(**vars(parser.parse_args(argv)))), end="")


if __name__ == "__main__":
    main()

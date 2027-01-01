"""Print the pinned accounting snapshot without writing or authorizing anything."""

import argparse
from pathlib import Path

from . import HOUR, account


def duration(ms):
    hours, remainder = divmod(abs(ms), HOUR)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{'-' if ms < 0 else ''}{hours}:{minutes:02}:{seconds:02}.{millis:03}"


def render(report):
    lines = [
        "# Generated D2 diagnostic charges",
        "",
        "The four readers closed at attempt 11. Each diagnostic used eight H100s in "
        "the original pool and earns zero training credit. All 32 QR7 cards remain reserved.",
        "",
        "| Study | Status | Limit | Billed wall | Overrun | H100 time | Capacity | Budget |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for x in report["entries"]:
        t = [duration(x[k]) for k in ("limit_ms", "billed_ms", "overrun_ms", "charge_ms")]
        flags = ["within" if x[k] else "**outside**" for k in ("capacity_ok", "budget_ok")]
        lines.append("| " + " | ".join([x["study"], x["status"], *t, *flags]) + " |")
    lines += [
        "",
        "Each bill enters diagnosis once. The campaign includes diagnosis. All durations "
        "use hours, minutes, seconds and milliseconds.",
        "",
        "| Scope | Prior paid | Paid after | QR7 held | Limit | Room |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    columns = ("prior_paid", "paid", "qr7_hold", "limit", "room")
    for name in ("diagnose", "campaign"):
        cells = [duration(report[name][k]) for k in columns]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    lines += [
        "",
        "Capacity assumes the retained QR7 holds. Budget checks both the original reservation "
        "and actual bill. This snapshot grants no authority to run work.",
        "",
        f"Reader evidence SHA-256 `{report['stage_sha256']}`  ",
        f"Diagnostic export SHA-256 `{report['input_sha256']}`",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("file", type=Path)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    print(render(account(args.file, sha256=args.sha256)), end="")

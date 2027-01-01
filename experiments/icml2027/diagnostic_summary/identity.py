"""Count equal inventory hashes before and after synchronization. No tensors are exposed."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from re import fullmatch

from generated_device.verify_result import validate

from . import PAIR, require, validate_arithmetic

SHARED = ("preclip", "clipped", "weights", "moments")


def digest(arithmetic):
    return sha256(json.dumps(arithmetic, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def project(raw, expected):
    require(sha256(raw).hexdigest() == expected)
    private = json.loads(raw)
    summary = validate(private)
    validate_arithmetic(summary)
    updates = private["updates"]
    counts = {}
    for pair in PAIR:
        a, b = (updates[k] for k in pair.split("_vs_"))
        local = sum(x == y for x, y in zip(a["local"], b["local"], strict=True))
        shared = {k: a["state"][k] == b["state"][k] for k in SHARED}
        counts[pair] = dict(equal_ranks=local, **shared)
    return dict(report_sha256=expected, summary_sha256=digest(summary), matches=counts), summary


def table(record, arithmetic):
    validate_arithmetic(arithmetic)
    require(set(record) == {"report_sha256", "summary_sha256", "matches"} and
            record["summary_sha256"] == digest(arithmetic) and
            fullmatch("[a-f0-9]{64}", record["report_sha256"]))
    rows = record["matches"]
    require(set(rows) == set(PAIR))
    lines = [
        "## Byte identity by snapshot", "",
        "| Comparison | First row, ranks equal | Pre-clip | Clipped | Weights and buffers | AdamW |",
        "|---|---:|---|---|---|---|",
    ]
    for pair, label in PAIR.items():
        row = rows[pair]
        n = row["equal_ranks"]
        require(set(row) == {"equal_ranks", *SHARED} and type(n) is int and 0 <= n <= 8)
        bits = [row[k] for k in SHARED]
        require(all(type(x) is bool for x in bits))
        exact = arithmetic["comparisons"][pair]["tensors"]["exact"]
        require(exact is (n == 8 and all(bits)))
        lines.append(f"| {label} | {n}/8 | " +
                     " | ".join("same" if b else "different" for b in bits) + " |")
    lines += [
        "",
        "The first row is measured locally before DDP synchronization. "
        "Each later column compares an entire shared inventory. A different hash can "
        "reflect a single bit. It says nothing about the size of the discrepancy, "
        "the first offending operation or which inventory exceeded tolerance.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("report", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--arithmetic", type=Path, required=True)
    args = p.parse_args()
    result, parsed = project(args.report.read_bytes(), args.sha256)
    require(json.loads(args.arithmetic.read_bytes())["summary"] == parsed)
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))

"""Regenerate the compact 65K paired table from the reviewed summary."""

import hashlib
import json
from pathlib import Path

PIN = "e413a029d401efcc40ee465a277c409aee1448264f1fe578882113be9c9ede50"


def cell(item, level):
    if level:
        return f'{item["mean"]:.6f}'
    lo, hi = item["ci95"]
    return f'{item["mean"]:+.6f} [{lo:+.6f}, {hi:+.6f}]'.replace("-", "−")


def table():
    raw = Path(__file__).with_name("f2-8954.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("unreviewed background evidence")
    report = json.loads(raw)
    scores = report["scores"]
    entries = [
        ("Base loss", "baseline_loss", "live"),
        ("Capped loss", "capped_loss", "live"),
        ("Recent-only loss", "recent_loss", "live"),
        ("Base minus capped", "capped_gain", "live"),
        ("16K minus capped 65K", "capped_over16", "live"),
        ("4K minus capped 65K", "capped_over4", "live"),
        ("Donated minus intact with cap", "capped_swap", "live"),
        ("Recent-only minus capped", "remote_contribution", "live"),
        (
            "Change in preceding contrast, intact minus donated",
            "remote_by_history",
            "live",
        ),
        ("Base minus capped with pointer off", "capped_gain", "off"),
    ]
    output = [
        "| Comparison in nats per target | Fixed cue | Native addresses |",
        "|---|---:|---:|",
    ]
    for title, key, suffix in entries:
        cells = [
            cell(scores[a + "_" + suffix][key], key.endswith("_loss"))
            for a in ("cue", "native")
        ]
        output.append("| " + " | ".join([title, *cells]) + " |")
    return "\n".join(output)


if __name__ == "__main__":
    print(table())

"""Render only a pinned public aggregate and its published parent."""

from argparse import ArgumentParser
from pathlib import Path

from remote_endpoint import table

from .analysis import PIN, TERMS, evidence, verify


def render(data, prior):
    d = verify(data, prior)
    original = prior["results"]["effects"]["all"]
    lines = [
        "# How sensitive are the 524K effects to single pairs?",
        "",
        "Post hoc analysis of the [final F2 development comparison](../remote_endpoint/TABLES.md) "
        "at 10 billion training positions, seed 42. [Method and checks](README.md)",
        "",
        f"**{d['native_joint_positive']} of 20 pairs** favored the intact full view over "
        "both the 262K crop and the exchanged full view with the pointer active. "
        "Both directions and all 256 targets per direction contribute to each pair. "
        f"In **{d['both_negative_on_deletion']} of 20** single-pair deletions both native "
        "means became negative together.",
        "",
        "| Contrast | Mean | Original 95% interval | Positive / 20 | Ties | Median | "
        "Range after one deletion |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in TERMS:
        r = d["effects"][key]
        lo, hi = r["drop_one_range"]
        if key == "exchange_minus_length":
            name, interval = "Exchange minus length", "—"
        else:
            name = table.LABELS[key]
            a, b = original[key]["ci95"]
            interval = f"[{a:+.6f}, {b:+.6f}]"
        lines.append(
            f"| {name} | {r['mean']:+.6f} | {interval} | {r['positive']} | {r['tied']} | "
            f"{r['median']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |"
        )
    lines += [
        "",
        "Units are nats per target. Signs use unrounded pair averages. Each deletion removes "
        "one reciprocal pair, keeping equal English and Chinese weight. A range spanning "
        "both signs means that dropping one pair can reverse the mean. The original "
        "pointwise intervals resample whole pairs within language. Deletion ranges describe "
        "sensitivity only.",
        "",
        "Exchange minus length compares the exchanged full view with the crop. The original "
        "study reported no interval for that difference. Query effects measure how adding "
        "the second read changes each contrast at fixed weights. The linear comparison fixes "
        "ordered addresses and disables direct copying.",
        "",
        "The original native and controlled linear criteria remain unmet. These 40 packed "
        "development histories cannot establish long-document comprehension or generalization.",
    ]
    return "\n".join(lines)


def load(aggregate, pin):
    return render(table.read(aggregate, pin), evidence(PIN))


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(load(args.aggregate, args.sha256))

"""Validate and present the two-source aggregate without model dependencies."""

from argparse import ArgumentParser
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import re

from . import anchors, expected, require, digest, fingerprint, DESIGN, PANEL, TERMS
from .run import program

CHECKS = (
    "recent writes",
    "FP32 additive reconstruction",
    "ordered exact pages",
    "both linear paths disabled",
    "reset invariance",
    "direct prefill",
    "suffix mutation",
    "original likelihoods at coincident routes",
)


def header():
    work = Counter()
    for i in range(8):
        work.update(expected(i < 2))
    row = anchors()
    return dict(
        schema="opening-direction-cases-v1",
        split="training",
        eligible_for_selection=False,
        arm="F2",
        seed=42,
        step=11650,
        panel=PANEL,
        design=DESIGN,
        implementation=program(),
        kernel=TERMS,
        checkpoint=row["checkpoint"],
        source_receipt=row["receipt"],
        positions=266240,
        changed=3840,
        discarded=4096,
        minimum_distance=262145,
        text_vocabulary=248070,
        targets=2048,
        windows=8,
        parents=2,
        work=dict(work),
        checks=list(CHECKS),
        axes=[["intact", "donor"], ["all", "conditional"], ["gain", "alignment", "kl"]],
    )


def _number(x):
    return type(x) is float and isfinite(x)


def _list(x, n):
    return type(x) is list and len(x) == n


def validate(a):
    h = header()
    require(
        type(a) is dict
        and set(a) == set(h) | {"cases", "receipt", "min_kl", "worst_identity"}
        and digest({k: a[k] for k in h}) == digest(h),
        "unknown provenance or work",
    )
    require(
        type(a["receipt"]) is str
        and re.fullmatch("[0-9a-f]{64}", a["receipt"])
        and a["receipt"] != a["source_receipt"]
        and _list(a["cases"], 2)
        and _number(a["min_kl"])
        and a["min_kl"] >= -2e-12
        and _number(a["worst_identity"])
        and 0 <= a["worst_identity"] <= 2e-12,
        "receipt or numerical controls",
    )
    for item in a["cases"]:
        require(
            type(item) is dict
            and set(item) == {"levels", "absent", "historical_rows"}
            and type(item["absent"]) is int
            and 0 <= item["absent"] <= 1024
            and _list(item["historical_rows"], 2)
            and all(
                type(k) is int and 0 <= k <= 1024 and k % 32 == 0
                for k in item["historical_rows"]
            )
            and _list(item["levels"], 2),
            "source coverage",
        )
        for x in item["levels"]:
            require(_list(x, 2), "wrong subset")
            for j, triple in enumerate(x):
                require(
                    _list(triple, 3) and all(map(_number, triple)), "incomplete metrics"
                )
                g, alignment, kl = triple
                require(
                    kl >= a["min_kl"] - 1e-15
                    and abs(g - (alignment - kl)) <= a["worst_identity"] + 1e-13
                    and (not j or item["absent"] > 0 or not any(triple)),
                    "inconsistent means",
                )
            if item["absent"] < 1024:
                require(
                    a["min_kl"] <= 0,
                    "skipped targets must have zero conditional entries",
                )
    return a


def passed(records, j):
    return all(
        (j == 0 or x["absent"] > 0)
        and x["levels"][0][j][0] > 0
        and x["levels"][0][j][0] > x["levels"][1][j][0]
        for x in records
    )


def reading(row):
    g, a, _ = row
    if g > 0:
        return "lower loss"
    if g < 0 and a > 0:
        return "positive slope, full change overshoots"
    if a <= 0:
        return "no positive step improves this logit direction"
    return "tie"


def verify(path, pin):
    require(fingerprint(path) == pin, "wrong result digest")
    raw = path.read_bytes()
    result = json.loads(raw)
    require(
        (json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
        == raw,
        "unexpected aggregate representation",
    )
    return validate(result)


def render(path, pin):
    a = verify(path, pin)
    records = a["cases"]
    main = passed(records, 0)
    second = passed(records, 1)
    status = lambda b: "passed" if b else "unmet"
    lines = [
        "# Which way does distant evidence move the forecast?",
        "",
        "[Protocol](DESIGN.md) · [Earlier comparison](../source_262/TABLES.md) · "
        "[Reproduction](README.md) · [Math](../opening_direction/README.md)",
        "",
        f"The directional criterion on both sources was **{status(main)}**. "
        f"The extension to the conditional subset was **{status(main and second)}**. "
        "Both require the intact opening to lower loss against reset and donor on each source. "
        "These are two training cases observed before the assigned update. "
        "The donor changes domains. Neither case enters model selection.",
        "",
        "All three predictions hold positions, exact pages and weights fixed. "
        "The pointer and external overlays are off. Reset drops all first-chunk writes. "
        "Intact and donor differ in only the first 3,840 inputs, at least 262,145 positions "
        "before the targets. The following 256 inputs are shared and can carry boundary effects.",
        "",
        "G is the loss saved relative to reset, in nats per target. "
        "A is its initial slope under logit interpolation. K is the forward KL cost. "
        "G equals A minus K. Positive I minus D favors the intact opening.",
        "",
    ]
    for j, name in enumerate(("All targets", "Targets absent from both openings")):
        lines.extend(["## " + name, ""])
        if j:
            lines.extend(
                [
                    "Condition the vocabulary on IDs absent from both openings. "
                    "Other targets contribute zero. Keep the denominator at 1,024 per source. "
                    "This score cannot be read as unconditional NLL. "
                    f"The two-source sign check was {status(second)}.",
                    "",
                ]
            )
        lines.extend(
            [
                "| Source | Count | G intact | A intact | K intact | G donor | A donor | K donor | G I minus D |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        values = []
        n = 0
        for label, r in zip(("A", "B"), records, strict=True):
            num = r["absent"] if j else 1024
            n += num
            i, d = (x[j] for x in r["levels"])
            values.append(i + d + [i[0] - d[0]])
            lines.append(
                f"| {label} | {num} | "
                + " | ".join(f"{v:+.8g}" for v in values[-1])
                + " |"
            )
        means = [(x + y) / 2 for x, y in zip(*values, strict=True)]
        lines.append(
            f"| Equal mean | {n} | " + " | ".join(f"{v:+.8g}" for v in means) + " |"
        )
        lines.append("")
        for name, source in zip(("A", "B"), records, strict=True):
            result = (
                "no qualifying targets"
                if j and not source["absent"]
                else reading(source["levels"][0][j])
            )
            lines.append(f"- Source {name} shows {result}.")
        lines.append("")
    lines.extend(
        [
            "The sign analysis concerns a shared scalar step in the measured output direction. "
            "An internal state change can alter that direction. The conditional analysis rules out "
            "directly copying a correct ID from the two exchanged spans. It cannot rule out "
            "local copying or related vocabulary.",
            "",
            "## Checks and work",
            "",
            "The private replay verified exact recent writes, fixed pages, disabled linear paths, "
            "the additive FP32 reconstruction, and the fixed first-window controls. "
            "The earlier unforced reader supplies an additional likelihood check wherever "
            "its pages match the translated short route.",
            "",
            "| Earlier predictions matched | Intact | Donor |",
            "|---|---:|---:|",
        ]
    )
    for label, case in zip(("A", "B"), records, strict=True):
        i, d = case["historical_rows"]
        lines.append(f"| {label} | {i} | {d} |")
    w = a["work"]
    lines.extend(
        [
            "",
            f"Maximum per-target identity discrepancy {a['worst_identity']:.3g} nats. "
            f"Minimum KL {a['min_kl']:.3g} nats including zero-filled sites.",
            "",
            f"{w['committed']:,} prefill positions, {w['reconstructed']:,} positions "
            f"checked through archived page writes, {w['decodes']} suffix decodes, "
            f"{w['mutations']} future label interventions and {w['vocab_rows']:,} "
            f"vocabulary rows in {w['tiles']} tiles. Each source has four overlapping "
            "histories. No confidence interval or population inference.",
            "",
            f"Aggregate SHA-256 {pin}",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    p = ArgumentParser(allow_abbrev=False, description=__doc__)
    p.add_argument("result", type=Path)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    print(render(a.result, a.sha256), end="")


if __name__ == "__main__":
    main()

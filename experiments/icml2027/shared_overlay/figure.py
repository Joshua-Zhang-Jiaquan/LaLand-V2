"""Rebuild the published 4K teacher-forced comparison with standard Python."""

from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
import argparse
import csv
import io
import json
import math


HERE = Path(__file__).resolve().parent
DOMAINS = ("english", "chinese", "math", "qa")
READERS = ("F2", "F2_off", "Qwen")
POLICIES = ("base", "fixed", "static", "posterior")
LABEL = dict(base="Original", fixed="Fixed", static="Static", posterior="Online")
NAMES = dict(F2="F2", F2_off="F2, pointer disabled", Qwen="Qwen3.5-4B")


def check(ok):
    if not ok:
        raise ValueError("unverified paired 4K comparison")


def flat(obj):
    for kind in (
        "scores",
        "gains",
        "gaps",
        "narrowing",
        "pointer_gain",
        "fixed_to_posterior",
    ):
        if kind in ("scores", "gains"):
            for r in READERS:
                for k in POLICIES[(1 if kind == "gains" else 0) :]:
                    yield kind, r, k, obj[kind][r][k]
        else:
            for k, row in sorted(obj[kind].items()):
                yield kind, "", k, row


def audit(x):
    r = x["results"]
    a = x["audit"]
    check(
        x["binding"]["split"] == "development"
        and x["binding"]["step"] == 9728
        and a["targets"] == 4096
        and a["documents"] == 16
        and a["trajectories"] == 48
    )
    check(
        r["seed"] == 42
        and r["draws"] == 10000
        and r["primary"] == "narrowing.posterior"
        and r["units"] == "bits per UTF-8 target byte"
        and len(list(flat(r))) == 36
    )
    for _, _, _, v in flat(r):
        lo, hi = v["ci95"]
        check(
            math.isfinite(lo)
            and math.isfinite(hi)
            and lo <= hi
            and sum(v[k] for k in ("positive", "negative", "ties")) == 16
            and set(v["by_domain"]) == set(DOMAINS)
            and abs(sum(v["by_domain"].values()) / 4 - v["mean"]) < 1e-11
        )
    check(
        a["independent_positive_lower"]
        is r["evidence_of_narrowing"]
        is (r["narrowing"]["posterior"]["ci95"][0] > 0)
    )
    for field in (*DOMAINS, "mean"):

        def value(o):
            return o[field] if field == "mean" else o["by_domain"][field]

        for k in POLICIES:
            gap = value(r["scores"]["F2"][k]) - value(r["scores"]["Qwen"][k])
            check(abs(value(r["gaps"][k]) - gap) < 1e-11)
            if k != "base":
                change = value(r["gaps"]["base"]) - gap
                check(abs(value(r["narrowing"][k]) - change) < 1e-11)
                check(
                    abs(
                        value(r["gains"]["F2"][k])
                        - value(r["gains"]["Qwen"][k])
                        - change
                    )
                    < 1e-11
                )
    return r


def table(x):
    r = audit(x)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "family",
            "reader",
            "contrast",
            "mean_bpb",
            "low",
            "high",
            *DOMAINS,
            "positive",
            "negative",
            "ties",
            "omit_min",
            "omit_max",
        ]
    )
    for family, reader, k, row in flat(r):
        z = row["leave_one_out"]
        writer.writerow(
            [
                family,
                reader,
                k,
                row["mean"],
                *row["ci95"],
                *[row["by_domain"][d] for d in DOMAINS],
                row["positive"],
                row["negative"],
                row["ties"],
                z["min"],
                z["max"],
            ]
        )
    return out.getvalue().rstrip("\n")


def svg(x):
    r = audit(x)
    dark = "#172D41"
    sub = "#476274"
    grid = "#DCE6EC"
    teal = "#006B65"
    rust = "#AA492A"
    doc = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1260",
        height="858",
        viewBox="0 0 1260 858",
        role="img",
    )
    ET.SubElement(doc, "title").text = (
        "How exact continuation lookup changes the F2 and Qwen3.5-4B language gap"
    )
    ET.SubElement(doc, "desc").text = (
        "Scores in bits per target byte and changes in their gap. The paired aggregate uses equal language-domain weights across 16 reused development documents."
    )

    def node(name, **kw):
        return ET.SubElement(
            doc, name, {k.replace("_", "-"): str(v) for k, v in kw.items()}
        )

    def label(x, y, t, sz=19, c=dark, b=400, a="start"):
        node(
            "text",
            x=x,
            y=y,
            font_size=sz,
            font_weight=b,
            fill=c,
            text_anchor=a,
            font_family="DejaVu Sans, sans-serif",
        ).text = t

    def line(x, y, X, Y, c=grid, w=1):
        node("line", x1=x, y1=y, x2=X, y2=Y, stroke=c, stroke_width=w)

    def mark(x, y, c, on=False):
        node(
            "circle",
            cx=x,
            cy=y,
            r=7,
            stroke=c,
            stroke_width=3,
            fill=c if on else "#ffffff",
        )

    def interval(x1, x2, y, c):
        line(x1, y, x2, y, c, 3)
        for at in (x1, x2):
            line(at, y - 6, at, y + 6, c, 2)

    node("rect", width=1260, height=858, fill="white")
    label(42, 43, "LaLand-V2   /   F2 at step 9,728   /   4K development", 18, sub, 700)
    label(
        42, 96, "What changes when both models get the same copy rule?", 34, dark, 700
    )
    label(
        42,
        132,
        "16 documents    •    4 domains    •    4,096 prediction targets    •    15,312 UTF-8 target bytes",
        20,
        sub,
    )
    line(42, 157, 1216, 157)
    label(42, 198, "A    Language loss", 24, dark, 700)
    label(354, 198, "Bits per target byte, lower is better", 19, sub)
    label(1213, 198, "Mean", 18, sub, 700, "end")
    rows = [
        (m, k, r["scores"][m][k]) for m in ("F2", "Qwen") for k in ("base", "posterior")
    ]
    upper = math.ceil(max(z["ci95"][1] for m, k, z in rows) * 2) / 2
    xx = lambda v: 338 + 705 * v / upper
    for i in range(5):
        v = i * upper / 4
        line(xx(v), 221, xx(v), 392)
        label(xx(v), 420, f"{v:.2f}", 16, sub, 400, "middle")
    for j, (model, k, row) in enumerate(rows):
        y = 240 + 43 * j + (9 if j >= 2 else 0)
        active = k == "posterior"
        c = teal if active else dark
        label(42, y + 6, NAMES[model], 19, c, 700)
        label(300, y + 6, "+ index" if active else "original", 17, sub, 400, "end")
        interval(*(xx(q) for q in row["ci95"]), y, c)
        mark(xx(row["mean"]), y, c, active)
        label(1213, y + 6, f"{row['mean']:.5f}", 20, c, 700, "end")
    line(42, 449, 1216, 449)
    label(42, 491, "B    Reduction in F2’s gap to Qwen", 24, dark, 700)
    label(
        1213,
        490,
        "Positive values favor F2’s relative improvement",
        18,
        sub,
        400,
        "end",
    )
    main = r["narrowing"]["posterior"]
    val = [main["mean"]] + [main["by_domain"][d] for d in DOMAINS]
    extent = max(
        0.01, math.ceil(max(abs(q) for q in (*val, *main["ci95"])) * 100) / 100
    )
    xx = lambda v: 692 + 350 * v / extent
    for i in range(-2, 3):
        v = i * extent / 2
        line(xx(v), 516, xx(v), 719, sub if i == 0 else grid, 2 if i == 0 else 1)
        label(xx(v), 747, (f"{v:+.3f}" if i else "0"), 16, sub, 400, "middle")
    for i, name in enumerate(("Equal-domain mean", "English", "Chinese", "Math", "QA")):
        v = val[i]
        y = 540 + i * 40
        c = teal if v >= 0 else rust
        label(42, y + 6, name, 19, dark, 700 if i == 0 else 400)
        if i == 0:
            interval(*(xx(q) for q in main["ci95"]), y, c)
        else:
            line(xx(0), y, xx(v), y, c, 3)
        mark(xx(v), y, c, True)
        label(1213, y + 6, f"{v:+.5f}", 19, c, 700, "end")
    line(42, 771, 1216, 771)
    label(
        42,
        803,
        "Whiskers show 95% intervals from 10,000 paired document resamples within domains. Domain rows show means.",
        17,
        sub,
    )
    label(
        42,
        833,
        "The online index uses earlier IDs only. These teacher-forced results describe a small, reused development panel.",
        17,
        sub,
    )
    return ET.tostring(doc, encoding="unicode")


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("format", choices=("csv", "svg"))
    p.add_argument("sha256")
    args = p.parse_args()
    content = (HERE / "paired-9728.json").read_bytes()
    check(sha256(content).hexdigest() == args.sha256)
    x = json.loads(content)
    print((table if args.format == "csv" else svg)(x))


if __name__ == "__main__":
    main()

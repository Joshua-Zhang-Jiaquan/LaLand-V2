"""Regenerate the comparison from the two recorded horizons and their timed CPU paths."""

from argparse import ArgumentParser
from html import escape
import math
from pathlib import Path

from read_time_131 import CHECKPOINT, CONFIG, HERE as TIME, read, verify_record
from . import PATHS, INDEX, DRAW_COUNT, require, workload

HERE = Path(__file__).resolve().parent
EARLY = "49bda29f16a282ee5e19f4fc0a7306831e48cb1551ff95393d063a7a8a34a660"
PLAN = "b8036a787e6eecc3e126c16168eaa6a84e2baa566d37d2c10a933595854a6529"
NAMES = dict(zip("ABCD", PATHS, strict=True))
COMPARISONS = (
    ("D", "A", "regret", "Shorten and use one query"),
    ("C", "A", "shorten_at_one", "Shorten at one query"),
    ("D", "B", "shorten_at_two", "Shorten at two queries"),
    ("B", "A", "remove_at_65", "Drop query two at 65K"),
    ("D", "C", "remove_at_131", "Drop query two at 131K"),
)


def close(x, y):
    require(math.isclose(x, y, rel_tol=0, abs_tol=2e-12), "arithmetic mismatch")


def value(entry):
    lo, hi = entry["ci95"]
    d = entry["by_domain"]
    require(
        all(math.isfinite(x) for x in (lo, hi, entry["mean"], d["en"], d["math"]))
        and lo <= hi
    )
    close(entry["mean"], (d["en"] + 11 * d["math"]) / 12)
    c = [entry[k] for k in ("positive", "negative", "ties")]
    require(all(type(i) is int and i >= 0 for i in c) and sum(c) == 36)
    return entry["mean"]


def reconcile(summary):
    require(set(summary) == set(PATHS) | set(INDEX))
    for scope in INDEX:
        row = summary[scope]
        for src, dst, key, _ in COMPARISONS:
            close(value(row[key]), value(row[NAMES[dst]]) - value(row[NAMES[src]]))
        close(
            value(row["interaction"]),
            value(row["remove_at_65"]) - value(row["remove_at_131"]),
        )
    for path in PATHS:
        target = value(summary["full"][path])
        for k, s in (
            ("length", "buffered"),
            ("identity", "exchanged"),
            ("index_gain", "none"),
        ):
            close(value(summary[path][k]), value(summary[s][path]) - target)


def validate(d, prior, t):
    require(d["selection"] is False and d["split"] == "training" and d["arm"] == "F2")
    require(
        (d["seed"], d["pairs"], d["targets"], d["primary"], d["draws"])
        == (42, 36, 18432, 11394, DRAW_COUNT)
    )
    require(
        d["domains"] == {"en": 3, "math": 33} and d["work_per_recipient"] == workload()
    )
    require(
        d["design"] == prior["design"] == PLAN
        and d["version"] == prior["version"] == "read-cost-131-v1"
    )
    require(d["order"] == prior["order"] and d["code"] == prior["code"])
    require(d["results"][:1] == prior["results"] and d["inputs"][:1] == prior["inputs"])
    require([v["step"] for v in d["inputs"]] == [10882, 11394])
    require(t["checkpoint"] == d["inputs"][1]["checkpoint"] == CHECKPOINT)
    a, b = d["results"]
    require(
        a["step"] == 10882 and b["step"] == 11394 and not a["primary"] and b["primary"]
    )
    require(a["change"] is None)
    for j in (a, b):
        reconcile(j["scores"])
        require(
            j["both_lower_positive"]
            is all(
                j["scores"]["short_one"][k]["ci95"][0] > 0
                for k in ("length", "identity")
            )
        )
    reconcile(b["change"])
    for name, p in b["scores"].items():
        for key, entry in p.items():
            close(
                value(b["change"][name][key]),
                value(entry) - value(a["scores"][name][key]),
            )
    return a["scores"], b["scores"], b["change"]


def load(quality, timing):
    p = HERE / "evidence"
    early = read(p / "step-10882.json", EARLY)
    d = read(p / "step-11394.json", quality)
    t = read(TIME / "trained-11394.json", timing)
    clock = verify_record(t)
    return validate(d, early, t), clock


def band(item):
    lo, hi = item["ci95"]
    return f"{value(item):+.6f} [{lo:+.6f}, {hi:+.6f}]"


def numbers(series, clock):
    old, new, change = series
    lines = [
        "# Neural context, number of queries and cost at a fixed 131K index",
        "",
        "The language results use 72 scheduled training histories in 36 reciprocal pairs. The cost comparison uses synthetic input on one CPU thread at the later checkpoint. All four paths share a continuation index over the same visible IDs.",
        "",
        "| Path | Neural length | Queries | NLL at 10,882 | NLL at 11,394 | CPU prefill (s) | CPU through 64 predictions (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, path in NAMES.items():
        width, n = CONFIG[k]
        t = clock["cpu"]["nanoseconds"][k]
        a, b = (s["full"][path]["mean"] for s in (old, new))
        lines.append(
            f"| {k} | {width+256:,} | {n} | {a:.6f} | {b:.6f} | {t['prefill']['median']/1e9:.3f} | {t['total']['median']/1e9:.3f} |"
        )
    lines += [
        "",
        "## Changes in nats per target",
        "",
        "Negative differences mean the new path scored better. Each cell gives the mean and pointwise 95% interval. The final column subtracts the earlier paired effect from the later paired effect on the same documents. The timing comparison is separate.",
        "",
        "| Path change | Step 10,882 | Step 11,394 | Later minus earlier |",
        "|---|---:|---:|---:|",
    ]
    for src, dst, key, label in COMPARISONS:
        row = [f"{src} → {dst} · {label}"] + [
            band(data["full"][key]) for data in series
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "| Query by length interaction | "
        + " | ".join(band(data["full"]["interaction"]) for data in series)
        + " |",
        "",
        "## What did the distant part of the index add?",
        "",
        "Positive differences favor the intact full index with the neural inputs held fixed. Both intervals must be above zero on A for a positive far-history result. The nominal width includes 256 targets. The buffered comparison retains 65,792 positions. The exchange replaces 65,280 older positions.",
        "",
        "| Step | Path | Buffered minus full | Exchanged minus intact |",
        "|---:|---|---:|---:|",
    ]
    for step, data in ((10882, old), (11394, new)):
        for k, path in NAMES.items():
            r = data[path]
            lines.append(
                f"| {step:,} | {k} | {band(r['length'])} | {band(r['identity'])} |"
            )
    lines += [
        "",
        "[Design](DESIGN.md) · [Paired scores](evidence/step-11394.json) · [CPU timings](../read_time_131/TABLES.md)",
    ]
    return "\n".join(lines) + "\n"


def chart(series, clock):
    data = series[1]["full"]
    base = "#122c3d"
    dim = "#456170"
    pale = "#cfdae0"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" width="1140" height="532" viewBox="0 0 1140 532">',
        "<title>F2 predictions and CPU time at step 11,394</title>",
        "<desc>Five paired changes in neural prefix and query count. Loss and time savings point right. The language check uses scheduled training histories. The timing check uses generated IDs.</desc>",
        '<rect width="1140" height="532" fill="#ffffff"/>',
    ]

    def label(x, y, s, size=14, color=base, weight=400, anchor="start"):
        parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-family="DejaVu Sans, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>'
        )

    def line(a, b, c, d, color, thick=1, dash=False):
        extra = ' stroke-dasharray="4 5"' if dash else ""
        parts.append(
            f'<line x1="{a:.1f}" y1="{b:.1f}" x2="{c:.1f}" y2="{d:.1f}" stroke="{color}" stroke-width="{thick}" stroke-linecap="round"{extra}/>'
        )

    label(
        30,
        38,
        "What changes with less neural context or one fewer query?",
        24,
        weight=700,
    )
    label(
        30,
        66,
        "F2, step 11,394  ·  Same sparse index over 130,816 visible IDs  ·  Values to the right of each reference favor the new path.",
        14,
        dim,
    )
    line(30, 86, 1110, 86, pale)
    label(30, 116, "Path change", 17, weight=700)
    label(30, 139, "A and B use 65K. C and D use 131K.", 13, dim)
    parts.append(
        '<rect x="20" y="155" width="1100" height="50" rx="5" fill="#eef7f8"/>'
    )
    groups = ([], [])
    for i, (src, dst, key, title) in enumerate(COMPARISONS):
        y = 185 + 54 * i
        label(30, y, f"{src} → {dst}", 15, "#0a5263", 700)
        label(91, y, title, 14, weight=700 if i == 0 else 400)
        cell = data[key]
        lo, hi = cell["ci95"]
        groups[0].append((-hi, -cell["mean"], -lo))
        t = clock["cpu"]["pairs"][src + "_over_" + dst]["total"]
        groups[1].append((t["minimum"], t["median"], t["maximum"]))
    for j, (x, center, title, sub, color) in enumerate(
        (
            (
                337,
                0.0,
                "Loss saved  ·  nats per target",
                "36 training pairs, mean and 95% interval",
                "#00796b",
            ),
            (
                740,
                1.0,
                "CPU time ratio  ·  old / new",
                "4 generated runs, median and range",
                "#3657a5",
            ),
        )
    ):
        vals = groups[j]
        z = max(abs(v - center) for g in vals for v in g)
        span = max(0.0005 if j == 0 else 0.02, z * 1.07)
        span = ceil_tick(span)
        off = x + 132

        def px(v):
            return off + 132 * (v - center) / span

        label(x, 116, title, 17, weight=700)
        label(x, 139, sub, 13, dim)
        for v in (center - span, center, center + span):
            line(
                px(v),
                160,
                px(v),
                419,
                "#748894" if v == center else pale,
                1.4 if v == center else 1,
                True,
            )
            tick = (f"{v:+.4f}" if v else "0") if j == 0 else f"{v:.3f}"
            label(px(v), 441, tick, 13, dim, anchor="middle")
        for i, (lo, mid, hi) in enumerate(vals):
            y = 180 + i * 54
            require(
                lo <= hi
                and min(lo, mid) >= center - span
                and max(mid, hi) <= center + span
            )
            line(px(lo), y, px(hi), y, color, 2.7)
            for a in (lo, hi):
                line(px(a), y - 5, px(a), y + 5, color, 1.6)
            parts.append(
                f'<circle cx="{px(mid):.1f}" cy="{y}" r="5.7" stroke="white" stroke-width="1.3" fill="{color}"/>'
            )
            label(
                x + 366,
                y + 5,
                f"{mid:+.5f}" if j == 0 else f"{mid:.4f}×",
                14,
                color,
                700,
                "end",
            )
    line(30, 461, 1110, 461, pale)
    label(
        30,
        486,
        "A and C use one query. B and D use two. The language panel includes 3 English and 33 mathematics pairs, 256 targets per text.",
        14,
        dim,
    )
    label(
        30,
        510,
        "CPU time includes prompt processing and 64 forced decisions on one thread. The ranges do not measure variation across GPUs.",
        14,
        dim,
    )
    return "\n".join(parts + ["</svg>"]) + "\n"


def ceil_tick(x):
    power = 10.0 ** (math.floor(math.log10(x)) - 1)
    return math.ceil(x / power) * power


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    for k in ("quality", "timing"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--format", choices=("svg", "markdown"), required=True)
    args = p.parse_args()
    fn = chart if args.format == "svg" else numbers
    print(fn(*load(args.quality, args.timing)), end="")

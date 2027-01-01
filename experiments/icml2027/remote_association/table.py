"""Check aggregate arithmetic and reproduce the F2 association report without raw text."""
import json
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULT = "bd0b5c04bfabc43dddc3a1a991e9fc615f3912358f843665aa75e7b4d9ef2658"
PARENT = "fafb4781809b22d609156bfe9491625212d00adaf46b5e02966bb81e24290335"
DESIGN = "ee2d20f3f3061af7efbdcf323e6177e4c08fbd2e119a4f6dfc723f0eb3491130"
PRIMARY = ("intact_gain", "interaction")
METRICS = ("mean", "en", "zh")
EFFECTS = {
    "intact_gain": "Native − factorized on intact openings",
    "interaction": "Exchange penalty change",
    "native_exchange": "Exchange penalty, native",
    "factorized_exchange": "Exchange penalty, factorized",
    "short_minus_factorized": "262K − factorized on intact openings",
}
LEVELS = {
    "native_intact": "Native, intact",
    "native_exchanged": "Native, exchanged",
    "factorized_intact": "Factorized, intact",
    "factorized_exchanged": "Factorized, exchanged",
    "short": "262K input",
}


def check(ok):
    if not ok:
        raise ValueError("unexpected aggregate, score or decision")


def close(a, b):
    check(isfinite(a) and isclose(a, b, abs_tol=5e-13, rel_tol=0))


def value(row, k):
    return row["mean"] if k == "mean" else row["by_domain"][k]


def verify(r):
    check((r["parents"], r["pairs"], r["targets"], r["seed"], r["draws"]) ==
          (40, 20, 10240, 42, 10000) and r["cluster_counts"] == dict(en=10, zh=10))
    first, later = r["slots"]["first"], r["slots"]["later"]
    check(first["targets"] == 320 and later["targets"] == 9920)
    for part in (r, first, later):
        check(part["levels"].keys() == LEVELS.keys() and part["effects"].keys() == EFFECTS.keys())
        for typ in ("levels", "effects"):
            for name, row in part[typ].items():
                close(row["mean"], (value(row, "en") + value(row, "zh")) / 2)
                lo, hi = row["ci95"]
                check(isfinite(lo) and isfinite(hi) and lo <= hi)
                if part is r:
                    for k in METRICS:
                        a, b = value(first[typ][name], k), value(later[typ][name], k)
                        close(value(row, k), (a + 31*b) / 32)
        for k in METRICS:
            ni, nd, pi, pd, short = [value(part["levels"][x], k) for x in LEVELS]
            check(min(ni, nd, pi, pd, short) >= 0)
            for name, want in zip(EFFECTS, (ni-pi, (pd-pi)-(nd-ni), nd-ni, pd-pi, short-pi),
                                  strict=True):
                close(value(part["effects"][name], k), want)
    check(isfinite(r["radius95"]) and r["radius95"] >= 0)
    for key in PRIMARY:
        row = r["effects"][key]
        lo, hi = row["simultaneous95"]
        close(lo, row["mean"]-r["radius95"])
        close(hi, row["mean"]+r["radius95"])
    check(r["both_positive"] is all(r["effects"][k]["simultaneous95"][0] > 0 for k in PRIMARY))


def render(r):
    verify(r)
    lines = [
        "# Removing key–value associations in the opening",
        "",
        "[Design](DESIGN.md) · [Aggregate](result.json) · [Matched endpoint](../remote_endpoint/README.md)",
        "",
        "F2 at 10B positions, seed 42. The intervention keeps the opening’s feature counts "
        "and per-head mean values. In each head it replaces the original key–value products "
        "with an outer product of those two summaries. The exact addresses stay fixed and "
        "the direct copy head stays off. Exchange swaps the first 258,048 positions within "
        "each of 20 reciprocal pairs. The short reader sees 262,144 positions.",
        "",
        "Both lower simultaneous bounds must be positive. **" +
        ("Passed." if r["both_positive"] else "Did not pass.") + "**",
        "",
        "## Loss per target",
        "",
        "All scores are nats. Each of 40 constructed histories contributes 256 targets. "
        "The first slot covers 320 predictions and the remaining slots cover 9,920.",
        "",
    ]
    def interval(b):
        return f"[{b[0]:+.7f}, {b[1]:+.7f}]"
    for typ, names in (("levels", LEVELS), ("effects", EFFECTS)):
        if typ == "effects":
            lines += [
                "## Paired differences",
                "",
                "A positive first row favors removing the association on intact histories. "
                "The second row subtracts the native exchange penalty from the factorized "
                "exchange penalty. Larger penalties indicate greater sensitivity to the opening.",
                "",
            ]
        lines += [
            "| Comparison | Mean | Pointwise 95% | Simultaneous 95% | English | Chinese | First slot | Later |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, label in names.items():
            row = r[typ][name]
            ci = interval(row["simultaneous95"]) if name in PRIMARY else "—"
            numbers = [value(row, k) for k in ("en", "zh")]
            numbers.extend(r["slots"][part][typ][name]["mean"] for part in ("first", "later"))
            values = " | ".join(f"{x:+.7f}" for x in numbers)
            lines.append(f"| {label} | {row['mean']:+.7f} | {interval(row['ci95'])} | {ci} | {values} |")
        lines.append("")
    lines.append("Intervals use 10,000 paired draws with ten pairs per language. Only the two "
                 "primary differences receive simultaneous intervals. Domain and slot breakdowns "
                 "are descriptive. This panel cannot establish generalization beyond these streams.")
    return "\n".join(lines)


def report():
    raw = (HERE / "result.json").read_bytes()
    check(sha256(raw).hexdigest() == RESULT and
          sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN and
          sha256((HERE.parent / "remote_endpoint/evidence/step-11778.json").read_bytes()).hexdigest()
          == PARENT)
    x = json.loads(raw)
    b = x["binding"]
    check(b["arm"] == "F2" and b["seed"] == 42 and b["positions"] == 10**10
          and b["step"] == 11778 and b["split"] == "development" and b["select"] is False
          and b["design"] == DESIGN and b["native_summary"] == PARENT
          and x["mutated"] == x["direct"] == 8 and x["intact_and_exchange"] == 80)
    return render(x["results"])


if __name__ == "__main__":
    print(report())

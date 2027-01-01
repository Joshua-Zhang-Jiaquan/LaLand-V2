"""Public consistency checks on matched leading-digit assignments. No model imports."""

from argparse import ArgumentParser
from hashlib import sha256
from math import fsum, isfinite, log, exp, log1p
from pathlib import Path

from digit_loss import report as digits
from digit_loss.report import ARMS, LABELS, eq, need
from sums_262 import table as sums

HERE = Path(__file__).resolve().parent
DESIGN = "e5c07b43df215b403b8487f319e049998c396209ebcfbb8f740e1358071a225a"
METRICS = (
    "assignment_credit",
    "assignment_nll",
    *(
        axis + "_" + field
        for axis in ("x", "y")
        for field in ("margin", "binary_nll", "centered_nll", "gap", "credit")
    ),
)
SIGNS = {k: -1 if k.endswith("nll") else 1 for k in METRICS}


def check_mode(row, ref):
    need(set(row) == set(METRICS))
    for k, v in row.items():
        need(type(v) in (int, float) and isfinite(v))
        if k.endswith("credit"):
            need(0 <= v <= 1)
        if k.endswith(("gap", "nll")):
            need(v >= 0)
    for axis in ("x_", "y_"):
        eq(row[axis + "margin"], ref[axis + "margin"])
        eq(row[axis + "binary_nll"], row[axis + "centered_nll"] + row[axis + "gap"])
        # Convexity of softplus. At least log(2) loss on each incorrect edge.
        m = row[axis + "margin"]
        need(row[axis + "centered_nll"] + 1e-10 >= max(-m, 0) + log1p(exp(-abs(m))))
        need(row[axis + "centered_nll"] + 1e-10 >= log(2) * (1 - row[axis + "credit"]))
    need(row["assignment_nll"] + 1e-10 >= log(2) * (1 - row["assignment_credit"]))


def summary_pair(result, left, right):
    need(set(result) == set(METRICS))
    for k, v in result.items():
        need(
            type(v) is list
            and len(v) == 3
            and all(type(x) in (float, int) and isfinite(x) for x in v)
        )
        point, lo, hi = v
        need(lo <= hi)
        if k.endswith("credit"):
            need(-1 <= lo <= hi <= 1)
        eq(point, SIGNS[k] * (left[k] - right[k]))


def audit(data):
    need(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN)
    need(
        set(data)
        == {
            "protocol",
            "panel",
            "digit_hash",
            "step",
            "span",
            "training_seed",
            "resampling",
            "readers",
            "contrasts",
        }
    )
    src = sums.read(digits.HERE / "errors.json", data["digit_hash"])
    digits.audit(src)
    need(data["protocol"] == DESIGN)
    for k in ("panel", "step", "span", "training_seed", "resampling"):
        need(data[k] == src[k])
    d = data["readers"]
    e = data["contrasts"]
    need(set(d) == set(ARMS) and set(e) == {*ARMS, "F2_vs_F1"})
    for a in ARMS:
        r = d[a]
        need(set(r) == set(sums.DOMAINS) and set(e[a]) == set(LABELS) - {"live"})
        t = sums.read(
            sums.HERE / "evidence" / (a + "-11650.json"), src["readers"][a]["aggregate"]
        )
        for lang, cell in r.items():
            need(set(cell) == set(LABELS))
            for mode, v in cell.items():
                check_mode(v, t["results"][lang][mode])
        for mode, v in r["all"].items():
            for k in METRICS:
                eq(2 * v[k], fsum(r[z][mode][k] for z in ("english", "chinese")))
            if mode != "live":
                summary_pair(e[a][mode], r["all"]["live"], v)
        if a == "F1":
            need(all(g["live"] == g["feedback_off"] for g in r.values()))
    summary_pair(e["F2_vs_F1"], d["F2"]["all"]["live"], d["F1"]["all"]["live"])


def tables(data):
    audit(data)
    d = data["readers"]
    yield "# Assigning four known leading digits to four edited prompts\n"
    yield (
        "The scorer knows the four correct digits and that each occurs exactly once. "
        "Credit splits ties. The loss is nats per four-way assignment among 24 permutations. "
        "The other losses are nats per prompt in two-choice comparisons. "
        "An uninformative assignment receives 4.17% credit and loss 3.1781. "
        "The [unassisted generations](../sums_262/TABLES.md) answer a different question.\n"
    )
    yield "| Reader | Intervention | Joint credit | Joint loss | X pair | Y pair | X binary | X centered | X gap | Y binary | Y centered | Y gap |"
    yield "|---|---|" + "---:|" * 10
    for a in ARMS:
        for mode, label in LABELS.items():
            r = d[a]["all"][mode]
            values = [
                a,
                label,
                f"{r['assignment_credit']:.2%}",
                f"{r['assignment_nll']:.5f}",
                f"{r['x_credit']:.2%}",
                f"{r['y_credit']:.2%}",
            ]
            values.extend(
                f"{r[x+'_'+k]:.5f}"
                for x in ("x", "y")
                for k in ("binary_nll", "centered_nll", "gap")
            )
            yield "| " + " | ".join(values) + " |"
    yield "\n## Paired changes\n"
    yield (
        "Positive values indicate more credit in percentage points or lower loss in nats in the first condition. "
        "Brackets show pointwise 95% intervals from 10,000 paired draws of whole families, stratified by language. "
        "The [aggregate](results.json) also gives gap changes as first minus second. "
        "A gap measures asymmetry of the two margins. Its reduction alone cannot indicate better predictions.\n"
    )
    yield "| Comparison | Joint credit (pp) | Joint loss | X centered loss | Y centered loss |"
    yield "|---|---:|---:|---:|---:|"

    def fmt(v, scale):
        x, l, h = [z * scale for z in v]
        return f"{x:+.4f} [{l:+.4f}, {h:+.4f}]"

    effects = data["contrasts"]
    pairs = [("F2 vs F1", effects["F2_vs_F1"])]
    for a in ARMS:
        pairs.extend(
            (a + " vs " + label.lower(), effects[a][k])
            for k, label in LABELS.items()
            if k != "live"
        )
    for name, row in pairs:
        yield "| " + " | ".join(
            [
                name,
                *(
                    fmt(row[k], s)
                    for k, s in (
                        ("assignment_credit", 100),
                        ("assignment_nll", 1),
                        ("x_centered_nll", 1),
                        ("y_centered_nll", 1),
                    )
                ),
            ]
        ) + " |"
    yield (
        "\n[Design](DESIGN.md) · Seed 42. Exploratory regrade on 40 reused families. "
        "Uniform credit is a reference for random assignment. There is no significance test against that reference. "
        "The intervals exclude variation between training seeds. No multiple-comparison adjustment."
    )


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--sha256", required=True)
    print("\n".join(tables(sums.read(HERE / "results.json", p.parse_args().sha256))))

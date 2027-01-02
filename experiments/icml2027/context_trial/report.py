"""Check and render the aggregate predictions of the frozen 16K comparison."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path


PIN = "b0af748d8fc1810f57c0b4226846b5a7bcc7c033a35962b986200dfa7703d55e"
CONTROLS = ("native", "edit", "complete", "shared", "cache", "context_alternative", "calibrated")
READERS = (*CONTROLS, "contextual")
NAMES = ("Native F2", "Sparse edit", "Full lexical", "Shared gate", "Neural cache",
         "Separate address", "Calibrated copy", "Contextual")
LABEL = dict(zip(READERS, NAMES, strict=True))
DOMAINS = ("english", "chinese", "math", "qa")


def require(ok):
    if not ok:
        raise ValueError("inconsistent contextual comparison")


def close(x, y):
    require(isclose(x, y, rel_tol=0., abs_tol=1e-12))


def check(x):
    """Tie published means and changes back to domain totals and family membership."""
    require((x["version"], x["split"], x["step"], x["positions_trained"], x["seed"],
             x["methods_checked"]) == ("context-trial-v1", "development", 11778, 10**10, 42, 25))
    r = x["results"]
    require((r["documents"], r["positions"], r["domain_counts"], r["choice"]) ==
            (64, 16384, [16] * 4, "contextual"))
    require(r["primary"] == list(CONTROLS) and r["reproduction"]["primary"] == list(CONTROLS[:-1]))
    require(set(r["nll"]) == set(r["accuracy"]) == set(x["domains"]) == set(READERS))
    require(set(r["comparison"]) == set(r["accuracy_differences"]) == set(CONTROLS))
    for k in READERS:
        d, c = x["domains"][k], r["change"][k]
        require(set(d) == set(DOMAINS))
        close(r["nll"][k], sum(v["nll"] for v in d.values()) / 4)
        close(r["accuracy"][k], c["correct"] / 16384)
        for name, v in d.items():
            change = r["domain_changes"][name][k]
            require(0 <= v["nll"] < 100 and 0 <= v["correct"] <= 4096
                    and v["correct"] == change["correct"]
                    and 0 <= change["added"] <= 4096 - change["correct"]
                    and 0 <= change["lost"] <= change["correct"]
                    and change["correct"] + change["added"] - change["lost"] ==
                    x["domains"]["contextual"][name]["correct"])
        for field in ("correct", "added", "lost"):
            require(c[field] == sum(r["domain_changes"][a][k][field] for a in DOMAINS))
        if k != "calibrated":
            for field in ("nll", "accuracy", "change"):
                require(r[field][k] == r["reproduction"][field][k])
    for key, ref in (("comparison", "nll"), ("accuracy_differences", "accuracy")):
        adj = 0.
        for j, (k, v) in enumerate(sorted(r[key].items(), key=lambda p: p[1]["p"])):
            adj = max(adj, min(1., (7 - j) * v["p"]))
            close(v["holm"], adj)
            require(0. < v["p"] <= 1. and v["wins"] + v["losses"] + v["ties"] == 64
                    and len(v["ci95"]) == 2 and v["ci95"][0] <= v["ci95"][1])
            diff = r[ref][k] - r[ref]["contextual"]
            close(v["mean"], diff if ref == "nll" else -diff)
            if ref == "nll":
                require(v["passes"] is (diff >= .01 and v["ci95"][0] > 0 and v["holm"] < .05))
            else:
                for a, b in zip((v["mean"], *v["ci95"]),
                                (r["accuracy_points"][k]["mean"], *r["accuracy_points"][k]["ci95"]),
                                strict=True):
                    close(a * 100., b)
            for name, value in zip(DOMAINS, v["domains"], strict=True):
                levels = x["domains"]
                if ref == "nll":
                    close(value, levels[k][name]["nll"] - levels["contextual"][name]["nll"])
                else:
                    close(value, (levels["contextual"][name]["correct"] - levels[k][name]["correct"]) / 4096.)
    for row in x["lookup"].values():
        require(sum(row[k] for k in ("exact", "short", "empty")) == 16384
                and 0 <= row["ambiguous"] <= 16384)
    for row in x["offline"].values():
        require(all(isfinite(v) for v in row.values()) and
                0 < row["minimum_seconds"] <= row["median_seconds"] <= row["maximum_seconds"]
                and row["minimum_seconds"] <= row["total_seconds"] / 64 <= row["maximum_seconds"])
    return r


def render(x):
    r = check(x)
    lines = [
        "# External predictions on the same F2 histories", "",
        "[Interpretation](README.md) · [Protocol](DESIGN.md) · [Aggregate](result.json)", "",
        "All eight predictors use the trained F2 pointer at step 11,778. Each scores 256 next "
        "tokens under the true prefix on each of 64 familiar 16K development texts. Each domain "
        "contributes 4,096 targets. Lower negative log likelihood (NLL) is better.", "",
        "| Reader | NLL | Top one | Correct | English | Chinese | Math | QA |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in READERS:
        means = " | ".join(f'{x["domains"][k][d]["nll"]:.6f}' for d in DOMAINS)
        lines.append(f'| {LABEL[k]} | {r["nll"][k]:.6f} | {100*r["accuracy"][k]:.3f}% | '
                     f'{r["change"][k]["correct"]:,} | {means} |')
    lines.extend(["", "## Paired loss gains", "",
                  "Positive differences favor the contextual reader. The interval is pointwise. "
                  "The p value uses Holm correction across all seven comparisons. A pass requires "
                  "at least 0.01 nats, a lower limit above zero and an adjusted p value below 0.05.",
                  "", "| Control | NLL gain | 95% interval | Documents won / lost / tied | Adjusted p | Pass |",
                  "|---|---:|---:|---:|---:|---|"])
    for k in CONTROLS:
        row = r["comparison"][k]
        a, b = row["ci95"]
        mark = "Yes" if row["passes"] else "No"
        lines.append(f'| {LABEL[k]} | {row["mean"]:+.6f} | [{a:+.6f}, {b:+.6f}] | '
                     f'{row["wins"]} / {row["losses"]} / {row["ties"]} | {row["holm"]:.7f} | {mark} |')
    lines.extend(["", "## Greedy changes", "",
                  "Gains are percentage points for contextual minus control. The last two columns "
                  "count positions corrected and broken by the contextual reader. Accuracy has its own "
                  "seven-comparison family.", "",
                  "| Control | Gain (pp) | 95% interval (pp) | Adjusted p | Corrected | Regressed |",
                  "|---|---:|---:|---:|---:|---:|"])
    for k in CONTROLS:
        c, a = r["change"][k], r["accuracy_points"][k]
        lo, hi = a["ci95"]
        lines.append(f'| {LABEL[k]} | {a["mean"]:+.4f} | [{lo:+.4f}, {hi:+.4f}] | '
                     f'{r["accuracy_differences"][k]["holm"]:.7f} | {c["added"]:,} | {c["lost"]:,} |')
    lines.extend(["", "## Domain differences", "",
                  "Each cell gives the loss gain in nats followed by the top-one change in "
                  "percentage points. These are descriptive.", "",
                  "| Control | English | Chinese | Math | QA |", "|---|---:|---:|---:|---:|"])
    for k in CONTROLS:
        paired = zip(r["comparison"][k]["domains"], r["accuracy_points"][k]["domains"], strict=True)
        cols = " | ".join(f"{v:+.6f} / {a:+.3f}" for v, a in paired)
        lines.append(f"| {LABEL[k]} | {cols} |")
    lines.extend(["", "## Offline work per document", "",
                  "Times in seconds include the work indicated in each row. The native trace "
                  "records wall time only. The external suite shares work between 25 readers. "
                  "Its total cannot be used as the cost of any one reader.", "",
                  "| Measurement | Median | Min | Max | Sum |", "|---|---:|---:|---:|---:|"])
    for k, label in (("native_with_features_wall", "Native capture with features, wall"),
                     ("external_all_25_wall", "All 25 external scores, wall"),
                     ("external_all_25_cpu", "All 25 external scores, process CPU"),
                     ("calibrated_wall", "Full calibrated lookup, wall"),
                     ("calibrated_cpu", "Full calibrated lookup, process CPU"),
                     ("lookup4_wall", "Cropped lookup, wall"),
                     ("lookup4_cpu", "Cropped lookup, process CPU")):
        v = x["offline"][k]
        cols = " | ".join(f'{v[m + "_seconds"]:.4f}' for m in ("median", "minimum", "maximum", "total"))
        lines.append(f"| {label} | {cols} |")
    lines.extend(["", "## Calibrated lookup counts", "",
                  "Both rows keep 16K neural input. Ambiguous positions are possible greedy "
                  "ties after accounting for rounding of the stored native log probabilities.", "",
                  "| Lookup | Exact | Short | Empty | Ambiguous |", "|---|---:|---:|---:|---:|"])
    for k, label in (("calibrated", "16K"), ("lookup4", "4K")):
        cols = " | ".join(f'{x["lookup"][k][m]:,}' for m in ("exact", "short", "empty", "ambiguous"))
        lines.append(f"| {label} | {cols} |")
    return "\n".join((*lines, ""))


def main():
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("aggregate", type=Path)
    a = p.parse_args()
    blob = a.aggregate.read_bytes()
    require(sha256(blob).hexdigest() == PIN)
    print(render(json.loads(blob)), end="")


if __name__ == "__main__":
    main()

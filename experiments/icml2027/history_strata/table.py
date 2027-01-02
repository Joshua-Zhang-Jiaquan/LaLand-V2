"""Render a single paired archive after reconciling coverage and outcome counts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

from . import GROUPS, CONTRASTS, require

LABELS = ("Early prompt only", "Kept prompt", "Earlier in suffix", "Unseen")
DISPLAY = dict(native="Native", contextual="Contextual", calibrated="Calibrated copy",
               context_alternative="Separate address", lookup4="Cropped lookup")


def checked(x):
    a = x["forecasts"]
    require(a["targets"] == 16384 and len(a["contributions"]) == 16, "wrong coverage")
    equal = lambda l, r: isclose(l, r, rel_tol=0., abs_tol=1e-12)
    for j, (left, right) in enumerate(CONTRASTS):
        q = a["contributions"][4*j:4*j+4]
        require(sum(y["targets"] for y in q) == a["targets"], "wrong denominator")
        for i, r in enumerate(q):
            require((r["left"], r["right"], r["group"]) == (left, right, GROUPS[i])
                    and r["targets"] == a["contributions"][i]["targets"] > 0
                    and 0 <= r["corrected"] + r["regressed"] <= r["targets"], "different groups")
            require(equal(100 * (r["corrected"] - r["regressed"]) / r["targets"],
                          r["inside_points"]), "invalid corrections")
            for k in ("points", "loss"):
                require(equal(r["inside_"+k] * r["targets"] / a["targets"], r[k]["mean"]),
                        "inconsistent contribution")
        for k in ("points", "loss"):
            require(equal(sum(v[k]["mean"] for v in q), a["totals"][j][k]), "wrong pooled gain")
    require(sum(t["early_only"] for t in x["screen"]["halves"]) == a["contributions"][0]["targets"],
            "inconsistent screen")
    return a


def cell(x):
    a, b = x["simultaneous"]
    return f'{x["mean"]:+.6f} [{a:+.6f}, {b:+.6f}]'


def render(x):
    r = checked(x)
    out = ["# Where the loss difference comes from", "",
           "[Interpretation](README.md) · [Protocol](DESIGN.md) · [Aggregate](result.json)", "",
           "Positive changes favor the second predictor. Within-group loss differences use "
           "targets in that row. Contributions divide by all 16,384 targets and add up to "
           "the overall change. Intervals are simultaneous across the 16 contributions "
           "for each metric. Accuracy changes are percentage points.", ""]
    for i, (left, right) in enumerate(CONTRASTS):
        out.extend([f"## {DISPLAY[left]} versus {DISPLAY[right]}", "",
                    "| Last occurrence | Targets | Within-group NLL gain | NLL contribution [95%] "
                    "| Corrected / regressed | Accuracy contribution [95%] |",
                    "|---|---:|---:|---:|---:|---:|"])
        for name, v in zip(LABELS, r["contributions"][4*i:4*i+4], strict=True):
            out.append(f'| {name} | {v["targets"]:,} | {v["inside_loss"]:+.6f} | {cell(v["loss"])} | '
                       f'{v["corrected"]} / {v["regressed"]} | {cell(v["points"])} |')
        t = r["totals"][i]
        out.extend(["", f'Overall change of {t["loss"]:+.6f} nats and {t["points"]:+.4f} percentage points.', ""])
    out.extend(["## Frozen contextual reader versus trained Credit", "",
                f'The step {x["step"]:,} training screen contains whole-document means. The two '
                "halves each contain eight documents from each of four domains. The table "
                "shows changes on **all** targets in those documents. It cannot show changes "
                "on the early-only tokens themselves.", "",
                "| Early-only count rank | Documents | Targets | Early-only targets | NLL gain | Accuracy gain |",
                "|---|---:|---:|---:|---:|---:|"])
    for v in x["screen"]["halves"]:
        out.append(f'| {v["group"]} | {v["documents"]} | {v["targets"]:,} | {v["early_only"]:,} | '
                   f'{v["loss"]:+.6f} | {v["points"]:+.4f} |')
    tied = x["screen"]["domains_tied_at_boundary"]
    out.extend(["", f"Source order broke ties at the boundary in {tied} domains. "
                "The split uses observed outcomes and is descriptive.", ""])
    return "\n".join(out)


def main():
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("aggregate", type=Path)
    p.add_argument("pin")
    a = p.parse_args()
    blob = a.aggregate.read_bytes()
    require(sha256(blob).hexdigest() == a.pin, "wrong summary")
    print(render(json.loads(blob)), end="")


if __name__ == "__main__":
    main()

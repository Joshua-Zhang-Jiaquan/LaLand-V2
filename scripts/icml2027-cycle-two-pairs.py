"""Paired cycle-two development diagnostics at a fixed number of updates."""

import argparse
import json
from pathlib import Path
import runpy

from confirmation_training.binding import bind
from cycle_two import layout
from cycle_two.campaign import Recipe, ROSTER, design, endpoint, require
from iterative.review import bill
from qwen4b.diagnostic import summarize, cases

PAIRS = (
    ("F2", "F1"),
    ("H2", "H1"),
    ("H1", "F1"),
    ("H2", "F2"),
    ("H2", "HF"),
    ("HD", "HT"),
    ("HT", "H2"),
    ("F2", "B0"),
)
prior = runpy.run_path(str(Path(__file__).with_name("icml2027-iterative-pairs.py")))
contrast = bind(prior["contrast"], development=layout, cases=layout.cases)


def subset(report, aligned):
    index = {(r["domain"], r["id"]): r for r in report["rows"]}
    values = []
    for meta, _ in aligned:
        row = index[meta["domain"], meta["id"]]
        require(
            meta["source"] == row["source"]
            and meta["suffix"] == row["suffix"]
            and meta["nbytes"] == row["bytes"],
            "different continuation",
        )
        values.append((meta, row["short"]["nll"]))
    return summarize(values)


def evaluate(private, pilot, arms, steps, aligned):
    reports = {}
    costs = {}
    small = {}
    pin = layout.commitment(pilot)
    for arm in arms:
        recipe = Recipe(**design(arm, steps))
        r = endpoint(private / "results" / recipe.id, recipe, pin)
        reports[arm] = r
        costs[arm] = bill(recipe, private, r["hours"])
        small[arm] = subset(r, aligned)
    pairs = {}
    for a, b in PAIRS:
        if {a, b} <= reports.keys():
            pairs[a + "-" + b] = dict(
                **contrast(reports[a], reports[b]), cost_ratio=costs[a] / costs[b]
            )
    return dict(
        split="development",
        steps=steps,
        seed=42,
        matched="positions",
        comparisons=pairs,
        diagnostic=small,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("private", "pilot", "primary", "base"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--steps", choices=(120, 512, 2048), type=int, required=True)
    p.add_argument("arms", nargs="+", choices=ROSTER)
    a = p.parse_args()
    aligned = list(cases(a.pilot, a.primary, a.base))
    print(
        json.dumps(
            evaluate(a.private, a.pilot, a.arms, a.steps, aligned),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )

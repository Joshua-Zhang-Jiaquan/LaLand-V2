"""Select the pilot action from the primary comparison and account for realized training cost."""

import argparse
import json
import math
from pathlib import Path

from compare import read, require


def action(report):
    require(
        report["seed"] == 42
        and report["precision"] == "BF16"
        and report["replicates"] == 10000
        and report["step"] == 2000
        and report["windows"] == 32,
        "unexpected comparison",
    )
    score = report["scores"]["macro"]
    gap = score["low_minus_full"]
    lower, upper = gap["ci95"]
    require(
        math.isfinite(lower)
        and math.isfinite(upper)
        and lower <= upper
        and math.isclose(score["low"] - score["full"], gap["delta"], abs_tol=1e-9),
        "invalid interval",
    )
    if upper < 0:
        return "diagnose_before_extending"
    if lower > 0:
        return "finish_both_positive"
    return "finish_both_unresolved"


def read_interval(folder, start, stop):
    rows = [json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()]
    rows = [row for row in rows if start < row["step"] <= stop]
    require(len(rows) == stop - start, "incomplete interval")
    for step, row in enumerate(rows, start + 1):
        require(
            row["step"] == step
            and row["total"] == step * 524288
            and row["positions"] == 524288
            and 0 < row["wall_seconds"] < math.inf,
            "invalid step or timing",
        )
    return rows


def checkpoints(rows):
    cost = 0
    result = []
    for row in rows:
        cost += row["wall_seconds"] * 8 / 3600
        if not row["validation"]:
            continue
        require(set(row["validation"]) == {"english", "chinese", "math", "qa"}, "incomplete CE")
        ce = sum(row["validation"].values()) / 4
        require(math.isfinite(ce) and ce > 0, "invalid CE")
        result.append(dict(step=row["step"], positions=row["total"], gpu_hours=cost, ce=ce))
    return result


def verify_pair(hl, low):
    for step, (x, y) in enumerate(zip(hl, low, strict=True), 955):
        require(
            x["step"] == y["step"] == step
            and all(
                x[k] == y[k] for k in ("sources", "active_targets", "lr_L", "total", "padding")
            ),
            f"mismatch at {step}",
        )


def costs(hl, low):
    verify_pair(hl, low)
    hl_rows, low_rows = checkpoints(hl), checkpoints(low)
    require(hl_rows[-1]["step"] == low_rows[-1]["step"] == hl[-1]["step"], "unmatched endpoints")
    closest = min(hl_rows, key=lambda row: abs(row["gpu_hours"] - low_rows[-1]["gpu_hours"]))
    return dict(
        hl=hl_rows,
        low=low_rows,
        hl_cost_ratio=hl_rows[-1]["gpu_hours"] / low_rows[-1]["gpu_hours"],
        nearest_hl_to_low_endpoint=closest["step"],
        relative_budget_difference=closest["gpu_hours"] / low_rows[-1]["gpu_hours"] - 1,
    )


def pilot_prefix(pilot, control, matched):
    hl_rows = read_interval(pilot / "a05/iterative", 954, 1250) + read_interval(
        pilot / "a06/I/iterative", 1250, 2000
    )
    low_rows = read_interval(control / "low", 954, 1250) + read_interval(
        matched / "low", 1250, 2000
    )
    return hl_rows, low_rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("pilot", "control", "matched", "report"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    report = read(a.report)
    summary = costs(*pilot_prefix(a.pilot, a.control, a.matched))
    for arm, mode in (("hl", "full"), ("low", "low")):
        require(
            abs(summary[arm][-1]["ce"] - report["scores"]["macro"][mode]) < 1e-5,
            "unexpected endpoint score",
        )
    print(json.dumps(dict(action=action(report), **summary), indent=2, allow_nan=False))

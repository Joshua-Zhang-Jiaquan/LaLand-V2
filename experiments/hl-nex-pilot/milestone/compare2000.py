"""Validate matched training and compute paired document intervals at step 2000."""

import argparse
import json
import math
from pathlib import Path

from compare import REPS, SEED, load_parts, read, require, summarize


def match(hl, low):
    runs = [read(root / "run.json") for root in (hl, low)]
    a, b = runs
    require(a["variant"] == "iterative" and a["history"], "Wrong H/L")
    require(b["variant"] == "low" and not b["history"], "Wrong low")
    for key in (
        "source",
        "foundation",
        "data",
        "seed",
        "layout",
        "branch",
        "origin",
        "horizon",
        "precision",
        "world",
        "tokenizer",
        "save_every",
    ):
        require(a[key] == b[key], f"Changed {key}")
    require(a["branch"] == 954 and a["seed"] == 42 and a["horizon"] == 3815, "Wrong run")
    require(a["world"] == 8 and a["precision"] == "bf16-fp32-scan", "Unexpected hardware")
    for k in a["config"].keys() | b["config"].keys():
        if k not in {"activation_gib", "ce_live_gib"}:
            require(a["config"].get(k) == b["config"].get(k), f"Changed recipe {k}")

    def rows(root):
        log = [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]
        return [r for r in log if 1250 < r["step"] <= 2000]

    result = {}
    ha, lb = rows(hl), rows(low)
    require(len(ha) == len(lb) == 750, "Wrong duration")
    for step, (x, y) in enumerate(zip(ha, lb, strict=True), 1251):
        require(x["step"] == y["step"] == step, "Wrong steps")
        require(x["positions"] == 524288 and x["total"] == step * 524288, "Token count")
        for key in ("sources", "lr_L", "active_targets", "positions", "total", "padding"):
            require(x[key] == y[key], f"Mismatch {key} at {step}")
        for row in (x, y):
            require(row["restored"] == (1250 if step == 1251 else None), "Unexpected restart")
            require(
                all(0 < row[k] < math.inf for k in ("seconds", "wall_seconds", "ce")),
                "Nonfinite metrics",
            )
    for label, seq in (("hl", ha), ("low", lb)):
        seconds = sum(r["seconds"] for r in seq)
        result[label] = dict(
            steps=len(seq),
            positions=750 * 524288,
            active_targets=sum(r["active_targets"] for r in seq),
            positions_per_second=750 * 524288 / seconds,
            gpu_hours=8 * sum(r["wall_seconds"] for r in seq) / 3600,
            peak_board_gib=max(r["peak_board_estimate"] for r in seq) / 2**30,
        )
    return result


def compare_arms(root, hl):
    hm, rows = load_parts(root / "hl2000", ["full", "zero_gate"])
    lm, low = load_parts(root / "low2000", ["low"])
    require(hm["step"] == lm["step"] == 2000, "Unexpected step")
    require(all(hm[k] == lm[k] for k in ("foundation", "data")), "Changed panel")
    require(rows.keys() == low.keys(), "Unpaired windows or masks")
    for folder, meta in ((hl, hm), (root / "low", lm)):
        manifest = read(folder / "step-00002000/complete.json")
        require(manifest["digest"] == meta["model"], "Wrong checkpoint")
        require(manifest["validation"] == meta["reference"], "Wrong validation")
    for key in rows:
        rows[key].extend(low[key])
    scores = summarize(rows, ["full", "zero_gate", "low"])
    for mode, meta in (("full", hm), ("low", lm)):
        require(abs(scores["macro"][mode] - meta["reference"]) < 1e-5, "Score mismatch")
    return dict(
        step=2000,
        precision="BF16",
        windows=32,
        replicates=REPS,
        seed=SEED,
        pieces=len(rows),
        scores=scores,
        training=match(hl, root / "low"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("result", type=Path)
    p.add_argument("iterative", type=Path)
    args = p.parse_args()
    print(json.dumps(compare_arms(args.result, args.iterative), allow_nan=False, indent=2))

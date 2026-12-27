"""Reconstruct matched arms from separate jobs. Count the recovery interval only once."""

import argparse
import json
from pathlib import Path

from compare import REPS, SEED, load_parts, read, require, summarize
from decision import costs, pilot_prefix, read_interval


def final_report(pilot, control, milestone, hl, low):
    roots = {"iterative": hl, "low": low}
    meta, rows = load_parts(hl / "scores", ["full", "zero_gate"])
    other, lowrows = load_parts(low / "scores", ["low"])
    require(rows.keys() == lowrows.keys(), "different development identities")
    for name in ("step", "data", "foundation"):
        require(meta[name] == other[name], name)
    require(meta["step"] == 3815, "wrong endpoint")
    for key in rows:
        rows[key].extend(lowrows[key])
    scores = summarize(rows, ["full", "zero_gate", "low"])
    runs = {}
    for variant, metrics, mode in (("low", other, "low"), ("iterative", meta, "full")):
        path = roots[variant] / variant
        run = runs[variant] = read(path / "run.json")
        saved = read(path / "step-00003815/complete.json")
        require(metrics["model"] == saved["digest"] and saved["run"] == run, "endpoint mismatch")
        require(
            run["variant"] == variant
            and run["history"] == (variant == "iterative")
            and run["seed"] == 42
            and run["horizon"] == 3815
            and run["branch"] == 954,
            "wrong arm or schedule",
        )
        require(abs(saved["validation"] - scores["macro"][mode]) < 1e-5, "score mismatch")
    for k in (
        "foundation",
        "source",
        "data",
        "tokenizer",
        "precision",
        "layout",
        "config",
        "seed",
        "world",
    ):
        require(runs["low"][k] == runs["iterative"][k], f"arm mismatch {k}")
    a, b = pilot_prefix(pilot, control, milestone / "l01")
    replay = read_interval(milestone / "r01/iterative", 2000, 2120)
    ha = read_interval(hl / "iterative", 2120, 3815)
    old = milestone / "b01/low"
    middle = milestone / "b02/low"
    for source, dest, step in ((old, middle, 2250), (middle, low / "low", 3750)):
        boundary = f"step-{step:08d}/complete.json"
        parent = read(source / boundary)
        imported = read(dest / boundary)
        require(
            parent["step"] == imported["step"] == step
            and imported["imported_from"]["digest"] == parent["digest"]
            and parent["files"] == imported["files"],
            "changed L restart",
        )
        require(
            dict(parent["run"], target=imported["run"]["target"])
            == imported["run"]
            == read(dest / "run.json"),
            "changed L settings",
        )
    first = read_interval(old, 2000, 2250)
    second = read_interval(middle, 2250, 3750)
    lb = read_interval(low / "low", 3750, 3815)
    for interval, start in ((replay, 2000), (ha, 2120), (first, 2000), (second, 2250), (lb, 3750)):
        require(
            interval[0]["restored"] == start and all(x["restored"] is None for x in interval[1:]),
            "unexpected restart",
        )
    timing = costs(a + replay + ha, b + first + second + lb)
    gate = scores["macro"]["low_minus_full"]["ci95"][0] > 0
    return dict(
        step=3815,
        positions=3815 * 524288,
        seed=42,
        replicates=REPS,
        bootstrap_seed=SEED,
        windows=32,
        precision="BF16",
        scores=scores,
        costs=timing,
        positive_development_lower_bound=gate,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("pilot", "control", "milestone", "hl", "low"):
        p.add_argument(field, type=Path)
    print(json.dumps(final_report(**vars(p.parse_args())), allow_nan=False, indent=2))

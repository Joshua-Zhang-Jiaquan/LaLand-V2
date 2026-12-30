"""Constant-rate stress check for the four provisional nominees at 34 screens."""

from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from . import COUNT, SEEDS, project

ROOT = Path(__file__).resolve().parents[3] / "results/icml2027/screens"
PROFILE = {
    "s27-flat-s42": "62ec69484afd8536552e19f95c6f1799f07ce2c029ed26b94160ecbd75995148",
    "s28-flat-loop-s42": "663dda4924e08d747e80d01754f746d233ae9b73539163f28770d7a1d1ea3a25",
    "s30-flat-ar-loop-s42": "d7b6b3a6b476cf4bc8a70cb19f5a27cf2fd93028bc1ce72afae9abcf7e419236",
    "s35-window-s42": "57c654b49fa4d6555252583ed0d720dee5472b0a4cbebbba8643b45e18bbc652",
}
PARENT = 10**10 - COUNT * 16 * 524288


def rate(name):
    raw = (ROOT / (name + ".json")).read_bytes()
    if sha256(raw).hexdigest() != PROFILE[name]:
        raise ValueError("changed development aggregate")
    row = json.loads(raw)
    [profile] = row["profiles"]
    cost = profile["cost"]
    if (
        row["step"] != 512
        or row["seed"] != 42
        or row["recipe"]["id"] != name
        or row["world"] != cost["world"]
        or row["world"] != 8
        or cost["width"] != 16384
        or profile["profile"]["first"] != 21
        or profile["profile"]["last"] != 120
    ):
        raise ValueError("invalid training profile")
    return cost["measured_positions_per_second"]


def times(speed):
    d = [(PARENT + j * 16 * 524288) * 8 / (speed * 3600) for j in range(COUNT + 1)]
    return dict(decisions=d, records=d[1:])


def stress():
    rates = {k.split("-")[0]: rate(k) for k in PROFILE}
    stamps = {k: times(v) for k, v in rates.items()}
    windows = {}
    for a, b in product(("s28", "s30"), ("s27", "s35")):
        scenario = {s: dict(candidate=stamps[a], control=stamps[b]) for s in SEEDS}
        check = project(scenario, bands=[0, 0.5, 1], tolerance=0.02)
        start = check["final_stage_after"]
        end = check["final_stage_through"]
        windows[a + "-" + b] = dict(
            speed_ratio=max(rates[a], rates[b]) / min(rates[a], rates[b]),
            lower_exclusive=start,
            upper_inclusive=end,
            common_524k_decision_time_exists=start < end,
            passes_scenario=bool(check["necessary_windows"]),
            illustrative_six_run_hours=3
            * (stamps[a]["decisions"][-1] + stamps[b]["decisions"][-1]),
        )
    return dict(
        projection_only=True,
        rates_width=16384,
        repeated_input_seeds=True,
        zero_overhead=True,
        final_stage_starts_after=PARENT,
        speed_ratio_must_be_less_than=10**10 / PARENT,
        bands=[0, 0.5, 1],
        throughput=rates,
        runs={
            k: {"after": s["decisions"][0], "through": s["decisions"][-1]}
            for k, s in stamps.items()
        },
        pairs=windows,
    )


if __name__ == "__main__":
    print(json.dumps(stress(), indent=2, sort_keys=True, allow_nan=False))

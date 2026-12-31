"""Reconcile pinned profile and stage records without private input."""

from math import isclose, isfinite
from . import (
    HERE,
    PROTOCOL,
    STOPS,
    check,
    cost,
    digest,
    file_hash,
    ident,
    measure,
    pin,
    positions,
    read,
)
from pathlib import Path


def verify(d, previous=None):
    a, n = d["arm"], d["step"]
    ident(a, n, d["checkpoint"])
    stage, part = STOPS[n]
    initial = n == part.start + 119
    prior = part.start - 1 if initial else part.start + 119
    check(
        d["version"] == "cycle-four-checkpoint-v1"
        and d["previous"] == prior
        and d["seed"] == 42
        and d["protocol"] == PROTOCOL == file_hash(HERE / "DESIGN.md")
        and d["width"] == part.width
        and d["implementation"]
        == digest(
            [
                file_hash(p)
                for p in (
                    HERE / "__init__.py",
                    Path(measure.__file__),
                    Path(cost.__file__),
                )
            ]
        )
        and d["positions"] == positions(n)
        and type(d["bytes"]) is int
        and d["bytes"] > 0,
        "receipt identity",
    )
    keys = {"previous", "current", "development", "profile", "replay"}
    check(
        all(
            pin(k)
            for k in (
                d["updates_sha256"],
                d["sensor_windows"],
                d["previous_checkpoint"],
                *d["sidecars"].values(),
            )
        )
        and d["previous_checkpoint"] != d["checkpoint"]
        and (
            (initial and d["reported_gate"] is None)
            or (not initial and type(d["reported_gate"]) is bool)
        ),
        "pin or gate mismatch",
    )
    if n in (10882, 11650) and (d["reported_gate"] or "extra" in d["sidecars"]):
        keys.add("extra")
    check(set(d["sidecars"]) == keys, "unexpected sidecars")
    x, y = d["interval"], d["periodic"]
    check(
        x["updates"] == n - prior
        and x["positions"] == positions(n) - positions(prior)
        and 0 < x["seconds"] < float("inf")
        and isclose(
            x["positions"] / x["seconds"], x["positions_per_second"], rel_tol=1e-12
        )
        and isclose(x["seconds"] / 450, x["optimizer_gpu_hours"], rel_tol=1e-12)
        and 0
        < x["optimizer_gpu_hours"]
        <= d["cumulative_optimizer_gpu_hours"]
        <= d["cumulative_trainer_gpu_hours"]
        < float("inf"),
        "unmatched update clocks",
    )
    check(
        0 < d["sensor_intervals"] <= n - prior
        and y["snapshots"] > 0
        and 0 <= y["mean_busy"] <= 1
        and (x["endpoint_busy"] is None or 0 <= x["endpoint_busy"] <= 1)
        and 0 < y["mean_fraction"] <= 1
        and 0 < y["mean_used_gib"] <= y["peak_used_gib"] < float("inf")
        and 0 < y["mean_watts"] < 2000
        and 0 < x["mean_board_fraction"] <= x["peak_fraction"] < 0.99
        and 0 < x["mean_max_rank_board_gib"] <= x["peak_board_gib"] < float("inf")
        and isfinite(d["development_nll"])
        and d["development_nll"] >= 0,
        "invalid telemetry",
    )
    if previous is not None:
        check(
            previous["arm"] == a
            and previous["step"] == prior
            and previous["reported_gate"] is not False
            and previous["checkpoint"] == d["previous_checkpoint"]
            and previous["sidecars"]["current"] == d["sidecars"]["previous"]
            and previous["cumulative_trainer_gpu_hours"]
            < d["cumulative_trainer_gpu_hours"]
            and isclose(
                previous["cumulative_optimizer_gpu_hours"] + x["optimizer_gpu_hours"],
                d["cumulative_optimizer_gpu_hours"],
                rel_tol=1e-12,
            ),
            "broken previous receipt",
        )
    if n == 8954:
        profile = read(
            HERE.parent / "window_gain/evidence/windows-8954.json",
            "265930be031514f44965585f6d3216d227d5397de3d0b21a4828a59b27101d98",
        )
        check(
            profile["readers"][a]["checkpoint"] == d["checkpoint"],
            "wrong first profile",
        )


def report():
    paths = sorted((HERE / "evidence").glob("*.json"))
    check(len(paths) > 0, "no reports")
    items = {}
    for path in paths:
        d = read(path)
        a, n = d["arm"], d["step"]
        check(path.name == f"{a}-{n}.json" and (a, n) not in items, "unrecognized name")
        items[a, n] = d
    for a, n in sorted(items):
        x = items[a, n]
        verify(x, items[a, x["previous"]] if n != 8954 else None)
    return items


def table(items):
    print("# Pinned long-stage records\n")
    print(
        "Values cover the interval since each reader’s preceding pin. Endpoint busy is a duration-weighted mean of update-end samples. Periodic busy and GiB per GPU use the independent monitor during updates without development. The gate column records the trainer’s decision. A profile has no promotion decision.\n"
    )
    print(
        "| End | Reader | Width | Updates | Positions/s | Optimizer GPU-h | Endpoint | Periodic | GiB/GPU | Snapshots | Reported gate |"
    )
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for a, n in sorted(items, key=lambda pair: pair[::-1]):
        d = items[a, n]
        x, y = d["interval"], d["periodic"]
        gate = {None: "Profile", True: "Pass", False: "Hold"}[d["reported_gate"]]
        end = "Missing" if x["endpoint_busy"] is None else f'{x["endpoint_busy"]:.2%}'
        print(
            f'| [{n:,}](evidence/{a}-{n}.json) | {a} | {d["width"]:,} | {x["updates"]:,} | {x["positions_per_second"]:,.0f} | {x["optimizer_gpu_hours"]:.4f} | {end} | {y["mean_busy"]:.2%} | {y["mean_used_gib"]:.2f} | {y["snapshots"]:,} | {gate} |'
        )


if __name__ == "__main__":
    table(report())

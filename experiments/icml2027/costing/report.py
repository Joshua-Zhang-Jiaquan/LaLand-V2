"""Reproduce the offline calibration report from shape probes and public pilot summaries."""

import gc
import json
from pathlib import Path

import torch

from .probe import ARMS, Case, probe


def grid():
    yield from (Case(arm) for arm in ARMS)
    yield Case("legacy", policy=(12, 1024, 66))
    yield Case("legacy", policy=(12, 1024, 60))
    yield Case("evidence-copy", "1b")
    yield Case("evidence-copy", "1b", policy=(2, 1024, 62))
    # Counterexample. Never submit this inherited 200M policy at 1B.
    yield Case("evidence-copy", "1b", policy=(12, 1536, 64))


def calibration(rows):
    """Only public, aggregate summaries of the historical 200M pilot are read."""
    public = Path(__file__).resolve().parents[3] / "results" / "hl-block200"
    profile = json.loads((public / "telemetry-2944.json").read_text())
    trial = json.loads((public / "calibration-923.json").read_text())
    device = profile["per_device"][0]
    capacity = device["memory_gib"] * 100 / device["memory_pct"]
    comparisons = []
    for row in rows:
        if row["arm"] == "legacy" and row["size"] == "200m":
            item = next(x for x in trial["trials"] if x["policy"] == row["policy"])
            board = item["max_board"] * capacity
            comparisons.append(
                dict(
                    policy=row["policy"],
                    logical_peak_gib=row["sampled_peak_gib"],
                    pilot_peak_board_gib=round(board, 3),
                    residual_gib=round(board - row["sampled_peak_gib"], 3),
                    pilot_positions_per_second=round(item["rate"]),
                )
            )
    if len(comparisons) != 3 or len({tuple(x["policy"]) for x in comparisons}) != 3:
        raise ValueError("need three distinct pilot calibration policies")
    return dict(
        board_capacity_gib=round(capacity, 3),
        observed_average_board_gib=round(device["memory_gib"], 3),
        sustained_packed_positions_per_second=round(profile["median_throughput_last_100"]),
        trials=comparisons,
    )


def report(rows):
    rows = list(rows)
    sequence = {(c.arm, c.size, c.policy): i for i, c in enumerate(grid())}
    if len(rows) != len(sequence) or not all(x["synthetic"] for x in rows):
        raise ValueError("incomplete grid")

    def key(x):
        return sequence[(x["arm"], x["size"], tuple(x["policy"]))]

    if sorted(map(key, rows)) != list(range(len(sequence))):
        raise ValueError("duplicate or missing case")
    rows.sort(key=key)
    return dict(
        torch=str(torch.__version__),
        schema=1,
        method="synthetic CPU shapes with three historical 200M H100 calibration points",
        calibration=calibration(rows),
        estimates=rows,
    )


def main():
    torch.set_num_threads(1)
    rows = []
    for case in grid():
        rows.append(probe(case))
        gc.collect()
    print(json.dumps(report(rows), allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()

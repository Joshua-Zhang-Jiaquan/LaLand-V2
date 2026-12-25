"""Reproduce the response to the H feedback review using the retained training path."""

import csv
import math
from pathlib import Path
from statistics import median

WINDOWS = ((1155, 1204), (1252, 1301), (1366, 1415), (1416, 1465), (1466, 1500))


def read_saved():
    saved = {}
    with Path(__file__).with_name("training.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            step = int(row["step"])
            if row["path_status"] != "committed" or step > 1500:
                continue
            if step in saved:
                raise ValueError(f"Duplicate retained step {step}")
            saved[step] = row
    if set(saved) != set(range(1, 1501)):
        raise ValueError("Expected the complete saved trajectory through step 1500")
    return saved


def window(saved, start, end):
    # The 200-step ramp is complete from 1154. Both t-1 and t must be past warmup.
    if start < 1155:
        raise ValueError("Cannot use the previous logged gate during the ramp")
    gates, grads, ratios = [], [], []
    for step in range(start, end + 1):
        gate = math.tanh(float(saved[step - 1]["gate"]))
        grad = float(saved[step]["grad_H"])
        if not (gate > 0 and math.isfinite(grad) and grad >= 0):
            raise ValueError(f"Undefined ratio at step {step}")
        gates.append(gate)
        grads.append(grad)
        ratios.append(grad / gate)
    return median(gates), median(grads), median(ratios)


def speed(saved, start, end):
    steps = [saved[i] for i in range(start, end + 1)]
    return sum(int(r["positions"]) for r in steps) / sum(float(r["seconds"]) for r in steps)


if __name__ == "__main__":
    saved = read_saved()
    print("Steps | Median multiplier | Median H gradient | Median per-step ratio")
    for start, end in WINDOWS:
        gate, grad, ratio = window(saved, start, end)
        print(f"{start:,}–{end:,} | {gate:.8f} | {grad:.8f} | {ratio:.5f}")
    low = speed(saved, 1, 954)
    hl = speed(saved, 955, 1250)
    print(f"L-only {low:,.0f} positions/s, H/L {hl:,.0f} positions/s")
    print(f"Throughput reduction {1 - hl / low:.1%}, time per position increase {low / hl - 1:.1%}")

"""Validate proposed shapes, update counts and linked-task demand. No training."""

import argparse
import json
from collections import Counter

from laland.hl_config import identity
from laland.hl_context import requests, stage_limits
from laland.hl_train import configuration, options

START, FORK, END, HORIZON = 954, 1250, 1378, 3815
ARMS = [("low", False), ("slow", False), ("slow", True), ("iterative", True)]
LINKED = 16777216


def config(variant, history, cap):
    flags = [
        "--size",
        "pilot",
        "--variant",
        variant,
        "--history" if history else "--no-history",
        "--horizon",
        str(HORIZON),
        "--steps",
        str(FORK if cap == 4096 else END),
        "--seed",
        "42",
        "--context",
        str(cap),
        "--micro",
        str(8 if cap == 4096 else 1),
        "--ce-chunk",
        "512",
    ]
    args = options(argparse.ArgumentParser()).parse_args(flags)
    c = configuration(args)
    if c["windows"] % (8 * args.micro) or c["windows"] * cap != 524288:
        raise ValueError("unmatched schedule")
    return c, dict(options=flags, accumulation=c["windows"] // (8 * args.micro))


def plan():
    arms = []
    for variant, history in ARMS:
        a, warm = config(variant, history, 4096)
        b, extension = config(variant, history, 16384)
        if any(a[k] != b[k] for k in a if k not in ("capacity", "windows", "context")):
            raise ValueError("incompatible stage configs")
        arms.append(dict(variant=variant, history=history, warm=warm, extension=extension))
    positions = (END - FORK) * 524288
    if stage_limits(16384, positions, FORK, HORIZON) != {16384: END}:
        raise ValueError("wrong endpoint")
    return dict(
        source=identity(),
        foundation=START,
        fork=FORK,
        end=END,
        horizon=HORIZON,
        new_4k_positions_per_arm=(FORK - START) * 524288,
        new_16k_positions_per_arm=positions,
        linked_positions_per_arm=LINKED,
        linked_window_demand=Counter(requests(16384, LINKED)),
        total_new_positions=len(ARMS) * (END - START) * 524288,
        arms=arms,
    )


if __name__ == "__main__":
    print(json.dumps(plan(), indent=2, allow_nan=False))

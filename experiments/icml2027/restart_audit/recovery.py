"""Verify the two replayed updates on all four readers against the frozen checkpoint."""

import argparse
import json
from pathlib import Path
from . import ARMS, check, read, STEP, digest
from .repetition import probes


def verify(root, interrupted):
    out = {}
    for arm in ARMS:
        role = "iterative-v4-" + arm.lower() + "-s42"
        saved = read(interrupted / role / "latest.json")
        probe = read(root / "results" / role / f"restart-{STEP}.json")
        check(
            saved["step"] == STEP and len(probe["updates"]) == 2, "incomplete restart"
        )
        scores = probes(probe, saved)
        out[arm] = dict(prior=digest(saved), receipt=digest(probe), **scores)
    return dict(
        readers=out,
        checkpoint=STEP,
        rank_updates=sum(item["rank_updates"] for item in out.values()),
        exact=sum(item["exact_rank_updates"] for item in out.values()),
        worst_sample=max(item["max_abs_sample"] for item in out.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("root", "interrupted"):
        p.add_argument("--" + k, type=Path, required=True)
    print(
        json.dumps(
            verify(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )

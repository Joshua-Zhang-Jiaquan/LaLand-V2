"""Rescore a verified development checkpoint on the same unsealed text as Qwen3.5-4B."""

import argparse
import json
import runpy
from pathlib import Path
import torch

from evaluation.development import score_suffix
from qwen4b.diagnostic import cases, summarize, check, digest


def script(name):
    return runpy.run_path(str(Path(__file__).with_name(f"icml2027-{name}.py")))


@torch.inference_mode()
def run(cycle, private, pilot, primary, base, arm, steps):
    subset = list(cases(pilot, primary, base))
    check(
        digest([r for r, _ in subset]) == script("qwen4b-development")["PANEL"],
        "different development panel",
    )
    reader = script(f"cycle-{cycle}-interventions")
    recipe = reader["Recipe"](**reader["design"](arm, steps))
    net, _ = reader["load"](private, pilot, recipe)
    rows = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for r, seq in subset:
            scores = score_suffix(net, torch.tensor([seq], dtype=torch.long))
            rows.append((r, scores[0]["nll"]))
    return dict(
        arm=arm,
        steps=steps,
        cycle=cycle,
        precision="cpu-bf16",
        split="development",
        **summarize(rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("private", "pilot", "primary", "base"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cycle", choices=["two", "three"], required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--steps", type=int, choices=[120, 512, 2048], required=True)
    print(json.dumps(run(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False))

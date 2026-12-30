"""Measure live tensor storage after clean prefix commits on one CPU BF16 stream."""

import argparse
import json
import runpy
from pathlib import Path

import torch
from evaluate import panel
from iterative.campaign import Recipe, design
from iterative.local import archive_bytes


@torch.inference_mode()
def measure(private, pilot, recipe):
    loader = Path(__file__).with_name("icml2027-iterative-interventions.py")
    model, _ = runpy.run_path(str(loader))["load"](private, recipe)
    text = torch.tensor(panel(pilot)[0, 0:1, :16384], dtype=torch.long)
    result = {}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for n in (1024, 2048, 4096, 8192, 16352, 16384):
            result[n] = archive_bytes(model.commit(text[:, :n]))
    return dict(
        arm=recipe.arm,
        steps=recipe.steps,
        seed=42,
        split="development",
        precision="cpu-bf16",
        batch=1,
        bytes_by_length=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--steps", required=True, type=int)
    args = parser.parse_args()
    result = measure(args.private, args.pilot, Recipe(**design(args.arm, args.steps)))
    print(json.dumps(result, indent=2, sort_keys=True))

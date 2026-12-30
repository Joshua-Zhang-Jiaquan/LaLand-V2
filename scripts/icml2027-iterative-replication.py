"""Compare the original S30 training path with the fresh A0 run after the profile pause."""

import argparse
import json
import math
from pathlib import Path

import torch
from data import read
from iterative.campaign import Recipe, design, identity, require
from training.audit import receipt


def load(folder, step):
    side = receipt(folder, step)
    side.pop("sha256")
    payload = torch.load(
        folder / f"step-{step:06d}.pt", weights_only=True, mmap=True, map_location="cpu"
    )
    require(payload["meta"] == side and side["seed"] == 42 and side["world"] == 8, "bad checkpoint")
    return payload


def difference(tensors):
    maximum = 0.0
    energy = 0.0
    error = 0.0
    count = 0
    for a, b in tensors:
        require(a.shape == b.shape and a.dtype == b.dtype, "tensor layout")
        for x, y in zip(a.flatten().split(262144), b.flatten().split(262144), strict=True):
            delta = x.double() - y.double()
            if not delta.numel():
                continue
            maximum = max(maximum, delta.abs().max().item())
            energy += x.double().square().sum().item()
            error += delta.square().sum().item()
            count += delta.numel()
    require(count and 0 < energy < math.inf and math.isfinite(error), "invalid tensor norm")
    return dict(elements=count, max_abs=maximum, relative_l2=math.sqrt(error / energy))


def compare(private, step):
    recipe = Recipe(**design("A0"))
    old = private / "results/s30-flat-ar-loop-s42"
    new = private / "results" / recipe.id
    original = load(old, step)
    replica = load(new, step)
    require(
        replica["meta"]["source"] == identity("research")
        and replica["meta"]["recipe"] == recipe.fixed()
        and original["meta"]["recipe"]["id"] == old.name
        and all(
            original["meta"][key] == replica["meta"][key]
            for key in ("inventory", "screen", "data", "tokens", "seed", "world")
        )
        and original["model"].keys() == replica["model"].keys(),
        "incompatible runs",
    )
    tensors = {
        "weights": difference((v, replica["model"][k]) for k, v in original["model"].items())
    }
    a, b = original["optimizer"], replica["optimizer"]
    require(
        a["param_groups"] == b["param_groups"] and a["state"].keys() == b["state"].keys(),
        "optimizer change",
    )
    keys = list(a["state"])
    require(
        all(a["state"][k]["step"] == b["state"][k]["step"] == step for k in keys),
        "optimizer cursor",
    )
    for key in ("exp_avg", "exp_avg_sq"):
        tensors[key] = difference((a["state"][k][key], b["state"][k][key]) for k in keys)

    def rows(folder):
        with (folder / "training.jsonl").open() as stream:
            return [json.loads(next(stream)) for _ in range(step)]

    x, y = rows(old), rows(new)
    require(
        all(
            r["step"] == s["step"] == i
            and all(r[k] == s[k] for k in ("lr", "packed", "batch", "tokens", "width"))
            for i, (r, s) in enumerate(zip(x, y, strict=True), 1)
        ),
        "changed schedule",
    )
    series = [abs(r["objective"] - s["objective"]) for r, s in zip(x, y, strict=True)]
    dev = [read(f / f"dev-{step}.json") for f in [old, new]]
    return dict(
        step=step,
        seed=42,
        optimizer_states=len(keys),
        first_objective_difference=next((i for i, v in enumerate(series, 1) if v), None),
        max_abs_objective=max(series),
        nll_delta=dev[1]["causal"] - dev[0]["causal"],
        tensors=tensors,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True, choices=(128, 512))
    args = parser.parse_args()
    print(json.dumps(compare(args.private, args.step), sort_keys=True, indent=2, allow_nan=False))

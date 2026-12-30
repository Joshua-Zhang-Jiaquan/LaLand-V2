"""Greedy CPU BF16 diagnostics on the 40 cycle-two development prompts only."""

import argparse
import runpy
import json
from pathlib import Path

import torch
from data import read
from evaluate import DOMAINS, probe
from evaluation.development import _digest
from cycle_two import layout
from cycle_two.campaign import Recipe, design, endpoint, require
from iterative.local import archive_bytes


def load(private, pilot, recipe):
    out = private / "results" / recipe.id
    result = endpoint(out, recipe, layout.commitment(pilot))
    step = recipe.steps
    payload = out / f"step-{step:06d}.pt"
    meta = read(payload.with_suffix(".json"))
    meta.pop("sha256")
    state = torch.load(payload, map_location="cpu", mmap=True, weights_only=True)
    require(state["meta"] == meta, "wrong checkpoint")
    with torch.device("meta"):
        model = recipe.build()
    model.load_state_dict(state["model"], strict=True, assign=True)
    # No teacher or target projection is used by the autoregressive decoder.
    return model.eval(), result


intervene = runpy.run_path(str(Path(__file__).with_name("icml2027-iterative-interventions.py")))[
    "intervene"
]


def sample(model, panel_rows, domain, j, trial):
    ordinal = layout._ordinal(domain, j)
    inputs, targets, pos = probe(
        panel_rows[domain, layout.FIRST + j], 16384, ordinal, 4200 + 100 * domain + ordinal
    )
    require(
        trial["domain"] == DOMAINS[domain]
        and trial["id"] == j
        and trial["source"] == _digest(inputs)
        and trial["gap"] == 16384 - 40 - (pos + 12),
        "different training monitor",
    )
    prefix = torch.tensor(inputs[0:1], dtype=torch.long)
    answer = torch.tensor(targets[0:1], dtype=torch.long)
    forced = torch.tensor([[[pos // 16, -1]]], dtype=torch.long)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        return intervene(model, prefix, answer, forced, 9000 + domain * 20 + ordinal)


@torch.inference_mode()
def evaluate(private, pilot, recipe):
    model, result = load(private, pilot, recipe)
    trials = {(r["domain"], r["id"]): r for r in result["trials"]}
    require(len(trials) == len(result["trials"]) == 40, "incomplete panel")
    dev = layout._documents(pilot)
    scores = {}
    archive = []
    for d, language in enumerate(DOMAINS[:2]):
        counts = {}
        drift = 0
        for j in range(20):
            trial = trials[language, j]
            row = sample(model, dev, d, j, trial)
            archive.append(row["bytes"])
            for mode, values in row["interventions"].items():
                bucket = counts.setdefault(mode, dict(first=0, exact=0, changed=0))
                for metric in bucket:
                    bucket[metric] += values[metric]
            drift += int(row["interventions"]["live"]["exact"] != trial["exact"])
        scores[language] = dict(n=20, exact_disagreements_vs_gpu=drift, counts=counts)
    return dict(
        arm=recipe.arm,
        steps=recipe.steps,
        seed=42,
        split="development",
        precision="cpu-bf16",
        prefix_positions=16352,
        peak_bytes={k: max(row[k] for row in archive) for k in archive[0]},
        languages=scores,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--steps", required=True, type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(args.private, args.pilot, Recipe(**design(args.arm, args.steps))),
            sort_keys=True,
            indent=2,
        )
    )

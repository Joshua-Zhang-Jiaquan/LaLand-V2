"""Greedy CPU BF16 diagnostics on the 40 original development prompts only."""

import argparse
import json
from pathlib import Path

import torch
from data import read
from evaluate import DOMAINS, panel, probe
from evaluation.development import _digest, _paired
from iterative.campaign import Recipe, design, endpoint, require
from iterative.local import archive_bytes


def load(private, recipe):
    out = private / "results" / recipe.id
    result = endpoint(out, recipe)
    _paired(result, result)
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


def four(model, state, seed, options):
    """Exact greedy AR prefix of the 32-token decoder, stopping after the answer."""
    require(model.cfg.decoder == "ar" and not model.training, "greedy AR evaluation only")
    y = torch.full((1, 1, 32), model.cfg.mask_id, dtype=torch.long, device=model.bos.device)
    rot = model.rotation(y, state.keys.size(1) * 16)
    plan, bank, _, _, _ = model.prepare(
        y, rot, False, False, state, diagnostics=options, seeds=seed, read_only=True
    )
    time = y.new_ones((1, 1))
    for i in range(4):
        h, _, mass = model.denoise(y, time, rot, plan, bank)
        slot = torch.zeros_like(y, dtype=torch.bool)
        slot[:, :, i] = True
        scores = model.score_slots(h, bank, slot)
        require(torch.isfinite(scores).all() and torch.isfinite(mass).all(), "nonfinite prediction")
        y[slot] = scores.argmax(-1)
    return y[:, 0, :4]


def intervene(model, prefix, answer, forced, seed):
    state = model.commit(prefix)
    scores = {}
    live = None
    for mode, options in (
        ("live", {}),
        ("no_memory", dict(no_memory=True)),
        ("no_feedback", dict(no_feedback=True)),
        ("no_pointer", dict(no_copy=True)),
        ("forced", dict(force=forced)),
    ):
        tokens = four(model, state, seed, options)
        if live is None:
            live = tokens
        hits = tokens == answer
        scores[mode] = dict(
            exact=int(hits.all()),
            first=int(hits[:, 0].all()),
            changed=int(not torch.equal(live, tokens)),
        )
    return dict(bytes=archive_bytes(state), interventions=scores)


def sample(model, panel_rows, domain, j, trial):
    inputs, targets, pos = probe(panel_rows[domain, j], 16384, j, 4200 + 100 * domain + j)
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
        return intervene(model, prefix, answer, forced, 9000 + domain * 20 + j)


@torch.inference_mode()
def evaluate(private, pilot, recipe):
    model, result = load(private, recipe)
    trials = {(r["domain"], r["id"]): r for r in result["trials"]}
    require(len(trials) == len(result["trials"]) == 40, "incomplete panel")
    dev = panel(pilot)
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
        **({"repair": recipe.repair} if recipe.repair else {}),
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
    parser.add_argument("--repair")
    parser.add_argument("--steps", required=True, type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(args.private, args.pilot, Recipe(**design(args.arm, args.steps, args.repair))),
            sort_keys=True,
            indent=2,
        )
    )

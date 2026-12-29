"""Freeze paired development recipes. No launch or scheduler side effects."""

import argparse
import json
from pathlib import Path

from analysis_dev.objectives import DESIGN
from ops.controller import digest, read, require, save, validate_spec
from training.config import Recipe

TEACHER = "results/obj-a1r1-s42/step-000128.pt"
TEACHER_DIGEST = "ed09f4eb31e1fe0490e01094bb3aa9702f1280c7fe48bdcd06ee869d1786b5d2"
COMMON = dict(
    size="200m",
    memory="additive",
    retrieval="exhaustive",
    supervision="evidence",
    copy_dim=64,
    adjusted=True,
    correction="surviving",
    decoder="diffusion",
    hierarchy=True,
)
COMPONENTS = {
    "07-evidence": dict(copy_dim=0),
    "08-pointer": {},
    "09-forget": dict(memory="forget"),
    "10-write": dict(memory="write"),
    "11-gated": dict(memory="gated"),
    "12-add-unadjusted": dict(adjusted=False),
    "13-gated-unadjusted": dict(memory="gated", adjusted=False),
    "14-index": dict(retrieval="indexed"),
    "15-recent": dict(retrieval="recent", supervision="none"),
    "16-linear": dict(retrieval="none", supervision="none", copy_dim=0),
    "17-lexical": dict(retrieval="lexical", supervision="none"),
    "18-subtraction": dict(correction="subtract"),
    "19-uncorrected": dict(correction="uncorrected"),
    "20-resident": dict(correction="evicted"),
}
ANCHORS = ("08-pointer", "14-index", "17-lexical")
CF = {"34-dense": 12, "35-window": 6, "36-linear": 10, "37-sparse": 10, "38-hybrid": 8}


def recurrent(anchor):
    require(anchor in ANCHORS, "unexpected anchor")
    carry = COMPONENTS[anchor]
    det = dict(refinement="deterministic", rounds=2)
    latent = dict(refinement="diffusion", rounds=2)
    other = {
        "21-local": det,
        "22-persistent": dict(det, location="persistent"),
        "23-latent": latent,
        "24-latent-persistent": dict(latent, location="persistent"),
        "25-hl-ar": dict(decoder="ar"),
        "26-hl-ar-loop": dict(det, decoder="ar"),
        "27-flat": dict(hierarchy=False),
        "28-flat-loop": dict(det, hierarchy=False),
        "29-flat-ar": dict(hierarchy=False, decoder="ar"),
        "30-flat-ar-loop": dict(det, hierarchy=False, decoder="ar"),
        "31-one": dict(det, rounds=1),
        "32-four": dict(det, rounds=4),
        "33-untied": dict(det, tied=False),
    }
    return {key: {**carry, **changes} for key, changes in other.items()}


def catalog(anchor=None):
    """
    The six legacy screens occupy slots 1..6. Only the last thirteen research
    slots depend on a frozen anchor. They must share it across all contrasts.
    """
    items = COMPONENTS if anchor is None else {**COMPONENTS, **recurrent(anchor)}
    out = {key: {**COMMON, **changes} for key, changes in items.items()}
    for label in CF:
        family = label.split("-", 1)[1]
        out[label] = dict(family=family, decoder="ar", size="200m")
        if family == "window":
            out[label].update(window=1024, tile=128)
    return out


def experiment(label, architecture, objective, *, size="200m", seed=42, phase="screen"):
    require(objective in DESIGN, "invalid loss")
    require(phase in ("screen", "confirmation", "transfer"), "invalid fresh run")
    require(
        (phase == "screen" and seed == 42 and size == "200m")
        or (phase == "confirmation" and seed in (42, 43, 44) and size == "200m")
        or (phase == "transfer" and seed == 45 and size == "1b"),
        "run size or seed",
    )
    a, r, w = DESIGN[objective]
    control = "family" in architecture
    model = "controls" if control else "research"
    cfg = dict(architecture, size=size)
    teacher = cfg.get("refinement") == "diffusion"
    if teacher and size == "1b":
        cfg["teacher_dim"] = 640
    route = cfg.get("supervision", "none") != "none"
    prefix = {"screen": "s", "confirmation": "c", "transfer": "t"}[phase]
    rid = f"{prefix}{label}-s{seed}"
    keep = CF.get(label, 12)
    config = dict(
        id=rid,
        seed=seed,
        model=model,
        steps=512 if phase == "screen" else 11778,
        architecture=cfg,
        answer_norm=a,
        answer_weight=w,
        router_norm=r,
        router_weight=0.05 if route else 0.0,
        state_weight=0.01 if teacher else 0.0,
        policy=[keep, 1024, 65] if size == "200m" else [1, 1024, 60],
        pin_steps=[128, 512],
        pin_hours=[1.0],
    )
    spec = dict(
        id=rid,
        phase=phase,
        kind="train",
        config=config,
        minutes=(120 if label in ("34-dense", "35-window") else 75) if phase == "screen" else 2880,
    )
    if teacher:
        spec["teacher"] = TEACHER
        config["teacher_sha256"] = TEACHER_DIGEST
    return spec


def qualification(spec):
    """Count real parameter shapes without materializing weights or touching data."""
    import torch

    validate_spec(spec)
    recipe = Recipe(**spec["config"])
    with torch.device("meta"):
        m = recipe.build()
        n = sum(p.numel() for p in m.parameters())
        active = sum(p.numel() for p in m.parameters() if p.requires_grad)
    size = recipe.architecture["size"]
    reference = 199635840 if size == "200m" else 1011708416
    require(abs(n / reference - 1) <= 0.02, "parameter mismatch")
    return dict(parameters=n, trainable=active, relative=n / reference - 1)


def extend(spec):
    require(spec["phase"] == "screen" and spec["config"]["steps"] == 512, "source")
    return dict(spec, phase="finalist", minutes=210, config=dict(spec["config"], steps=2048))


def check_objective(result):
    require(
        result["split"] == "development"
        and result["endpoint"] == 512
        and result["positions"] == 268435456
        and set(result["arms"]) == set(result["checkpoints"]) == set(DESIGN)
        and len(set(result["checkpoints"].values())) == 6,
        "objective record",
    )
    scores = result["arms"]
    for r in scores.values():
        require(
            set(r["short_relative"]) == {"english", "chinese", "math", "qa"}
            and r["eligible"] == (max(r["short_relative"].values()) <= 0.020000000000001),
            "inconsistent domain gate",
        )
    eligible = sorted(
        (k for k in scores if scores[k]["eligible"]),
        key=lambda k: (
            -scores[k]["net_count"],
            scores[k]["linked_first_nll"],
            scores[k]["block_start_nll"],
            k,
        ),
    )
    require(
        eligible and eligible == result["eligible_order"] and eligible[0] == result["objective"],
        "objective ranking",
    )
    return eligible[0]


def write_recipes(output, result, anchor=None, labels=None):
    objective = check_objective(read(result))
    items = catalog(anchor)
    if labels:
        require(len(set(labels)) == len(labels) and set(labels) <= items.keys(), "wrong subset")
        items = {label: items[label] for label in labels}
    specs = [experiment(label, cfg, objective) for label, cfg in items.items()]
    counts = {s["id"]: qualification(s) for s in specs}
    unique = [json.dumps(s["config"]["architecture"], sort_keys=True) for s in specs]
    require(len(set(unique)) == len(unique), "duplicate arms")
    output.mkdir(parents=True, exist_ok=False)
    for s in specs:
        save(output / (s["id"] + ".json"), s, exclusive=True)
    save(
        output / "index.json",
        dict(
            split="development",
            seed=42,
            anchor=anchor,
            objective=objective,
            selection_digest=digest(result),
            counts=counts,
            recipes={s["id"]: digest(output / (s["id"] + ".json")) for s in specs},
        ),
        exclusive=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--objectives", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--anchor", choices=ANCHORS)
    cli.add_argument("--labels", nargs="+")
    args = cli.parse_args()
    write_recipes(args.out, args.objectives, args.anchor, args.labels)

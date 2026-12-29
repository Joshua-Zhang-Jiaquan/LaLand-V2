"""Commit the schedule, original checkpoint, worker code and unchanged optimizer."""

import hashlib
import itertools
import json
import math
import re
from dataclasses import asdict
from pathlib import Path

import torch
from data import bundles, bundle_path, check, read, sha
from training.config import ENDS, STARTS, STEPS, INVENTORY, LONG_DEV, LINKS, Recipe, identity
from .policy import WIDTH, schedule

VERSION = "long-training-65536-v1"
WORLD = 8
ROWS = 16
BASE = 8834
FIRST = 8835
REPLAY = 8836
PROFILE = 8954
LAST = 10882
TOKENS = tuple(itertools.accumulate((w * b for _, w, b in STEPS), initial=0))
PARTS = tuple(x for x in bundles() if FIRST <= x[0] <= LAST)
PARENT_FILES = (
    "step-008834.json",
    "dev-128.json",
    "dev-8834.json",
    "training.jsonl",
    "cost.jsonl",
    "profile-16384.json",
    "execution-16384.json",
    "replay-16384.json",
    "cost-profile-16384.json",
)


def schedule_guard():
    check(
        ENDS[:2] == (BASE, LAST)
        and STARTS[1] == FIRST
        and FIRST + 119 == PROFILE
        and STEPS[: BASE - 1] == ((0, 16384, 32),) * 8833
        and STEPS[BASE - 1] == (0, 15936, 16)
        and STEPS[BASE:LAST] == ((1, WIDTH, ROWS),) * 2048
        and PARTS == tuple((FIRST + 128 * i, WIDTH, ROWS, 128) for i in range(16))
        and (BASE, 15936, 16, 1) in bundles()
        and TOKENS[BASE] == 4631290880
        and TOKENS[LAST] == 6778774528,
        "unexpected schedule",
    )


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def is_hash(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) is not None


def check_tree():
    # Bind every dependency to the approved checkout, including the observer.
    import architecture
    import controls
    import data
    import evaluate
    import evaluation
    import model
    import training
    from training import execution

    here = Path(__file__).resolve().parent.parent
    for package in (architecture, controls, evaluation, training):
        check(
            Path(package.__file__).resolve().parent == here / package.__name__,
            "mixed research packages",
        )
    for module in (data, evaluate, model):
        check(
            Path(module.__file__).resolve().parent == here.parent / "hl-block200",
            "mixed block source",
        )
    check(
        hasattr(execution.Trace(torch.device("cpu")), "mass_checks"), "mass-audit base required"
    )


def source():
    base = Path(__file__).resolve().parent
    return digest({p.name: sha(p) for p in sorted(base.glob("*.py"))})


def checked_plan(path, expected):
    raw = path.read_bytes()
    check(is_hash(expected) and hashlib.sha256(raw).hexdigest() == expected, "plan digest")
    plan = json.loads(raw)
    check(raw == canonical(plan), "noncanonical policy receipt")
    return plan


def parent_plan(parent, expected, policy):
    """Create a path-free content commitment. Never rewrite a historical sidecar."""
    schedule_guard()
    step_file = parent / "step-008834.pt"
    meta = read(step_file.with_suffix(".json"))
    check(
        is_hash(expected) and expected == meta.pop("sha256") == sha(step_file),
        "wrong parent checkpoint",
    )
    check(
        read(parent / "latest.json") == dict(step=BASE, file=step_file.name, sha256=expected),
        "parent not committed at 8834",
    )
    check(not meta.get("blocked") and "long_execution" not in meta, "ineligible parent")
    recipe = Recipe(steps=LAST, **meta["recipe"])
    execution = schedule(recipe, policy)
    check(
        meta["recipe"] == recipe.fixed()
        and meta["seed"] == recipe.seed
        and meta["world"] == WORLD
        and meta["step"] == BASE
        and meta["tokens"] == TOKENS[BASE]
        and meta["inventory"] == INVENTORY
        and meta["long_dev"] == LONG_DEV
        and meta["screen"] == meta["data"]["screen"]
        and is_hash(meta["screen"])
        and meta["annotations"]
        == (LINKS if meta["config"]["supervision"] in ("both", "evidence") else None)
        and meta["source"] == identity(recipe.model)
        and is_hash(meta["release_sha256"]),
        "unrecognized frozen source or parent cursor",
    )
    check(
        set(meta["data"]) == {bundle_path(parent, s).name for s, *_ in bundles() if s <= BASE}
        and all(is_hash(v) for v in meta["data"].values()),
        "incomplete 16K release commitments",
    )
    check(
        all(
            (parent / name).is_file() and not (parent / name).is_symlink()
            for name in PARENT_FILES
        )
        and not step_file.is_symlink(),
        "missing frozen evidence",
    )
    return dict(
        version=VERSION,
        extension_sha256=source(),
        base_sha256=meta["source"],
        parent_release_sha256=meta["release_sha256"],
        parent_sha256=expected,
        files={name: sha(parent / name) for name in PARENT_FILES},
        policy=policy,
        execution=asdict(execution),
        archive="original",
        first=FIRST,
        last=LAST,
    )


def plan_recipe(parent, plan):
    meta = read(parent / "step-008834.json")
    check(
        sha(parent / "step-008834.json") == plan["files"]["step-008834.json"]
        and plan["extension_sha256"] == source(),
        "changed parent or extension",
    )
    recipe = Recipe(steps=LAST, **meta["recipe"])
    check(
        recipe.fixed() == meta["recipe"]
        and identity(recipe.model) == plan["base_sha256"]
        and asdict(schedule(recipe, plan["policy"])) == plan["execution"],
        "policy or base identity",
    )
    return recipe


def lineage(recipe, model, plan, release, verified):
    check(is_hash(release), "approved release manifest required")
    return dict(
        config=asdict(model.cfg),
        recipe=recipe.fixed(),
        seed=recipe.seed,
        world=WORLD,
        source=plan["base_sha256"],
        release_sha256=release,
        inventory=INVENTORY,
        screen=verified["screen"],
        long_dev=LONG_DEV,
        annotations=LINKS if model.cfg.supervision in ("both", "evidence") else None,
        long_execution=plan,
    )


def parent_lineage(base):
    before = dict(base)
    extension = before.pop("long_execution")
    before["release_sha256"] = extension["parent_release_sha256"]
    return before


def validate_meta(meta, expected, step, verified):
    check(
        type(step) is int
        and BASE <= step <= LAST
        and meta["step"] == step
        and meta["tokens"] == TOKENS[step]
        and all(meta[k] == v for k, v in expected.items()),
        "wrong continuation lineage",
    )
    check(
        meta["data"]
        == {
            name: verified[name]
            for i, *_ in bundles()
            if i <= step
            for name in [bundle_path(Path("."), i).name]
        },
        "wrong data frontier",
    )
    check(
        math.isfinite(meta["hours"])
        and meta["hours"] > 0
        and set(meta["replays"]) == ({"0", "1"} if step >= REPLAY else {"0"}),
        "missing accounting",
    )


def optimizer_boundaries(snapshot, model, opt, recipe, step, tokens):
    """Check the complete AdamW cursor before assigning any weights or moments."""
    reference = model.state_dict()
    weights = snapshot["model"]
    check(
        reference.keys() == weights.keys()
        and all(
            x.shape == weights[k].shape and x.dtype == weights[k].dtype
            for k, x in reference.items()
        ),
        "model dtype or shape changed",
    )
    given = snapshot["optimizer"]
    groups = given["param_groups"]
    layout = opt.state_dict()["param_groups"]
    check(len(groups) == len(layout) == len(opt.param_groups) == 2, "optimizer layout")
    names = []
    counters = []
    for stored, want, live in zip(groups, layout, opt.param_groups, strict=True):
        check(
            stored["params"] == want["params"]
            and stored["lr"] == recipe.lr(step, tokens)
            and all(
                stored[k] == want[k]
                for k in ("eps", "weight_decay", "betas", "maximize", "amsgrad", "fused")
            ),
            "optimizer recipe changed",
        )
        for key, p in zip(stored["params"], live["params"], strict=True):
            names.append(key)
            state = given["state"].get(key)
            check(
                isinstance(state, dict)
                and set(state) == {"step", "exp_avg", "exp_avg_sq"}
                and all(
                    state[k].dtype == p.dtype and state[k].shape == p.shape
                    for k in ("exp_avg", "exp_avg_sq")
                )
                and state["step"].numel() == 1
                and state["step"].is_floating_point(),
                "missing AdamW moments",
            )
            counters.append(state["step"].reshape(()))
    check(
        len(names) == len(set(names)) == len(given["state"]) > 0
        and bool((torch.stack(counters) == step).all()),
        "partial optimizer update",
    )


def restore(path, digest, model, opt, recipe, expected, step, verified):
    """Validate before replacement, then release stale optimizer buffers before transfer."""
    meta = read(path.with_suffix(".json"))
    check(
        path.name == f"step-{step:06d}.pt"
        and is_hash(digest)
        and digest == meta.pop("sha256") == sha(path),
        "checkpoint receipt",
    )
    validate_meta(meta, expected, step, verified)
    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    check(ckpt["meta"] == meta, "checkpoint metadata changed")
    optimizer_boundaries(ckpt, model, opt, recipe, step, TOKENS[step])
    opt.zero_grad(set_to_none=True)
    opt.state.clear()
    model.load_state_dict(ckpt["model"], strict=True)
    opt.load_state_dict(ckpt["optimizer"])
    with torch.no_grad():
        tensors = list(model.state_dict().values()) + [
            st[k] for st in opt.state.values() for k in ("exp_avg", "exp_avg_sq")
        ]
        # Scalar reductions avoid allocating a full embedding-sized Boolean mask.
        norms = torch.stack(
            [torch.linalg.vector_norm(x.float()) for x in tensors if x.is_floating_point()]
        )
        check(bool(torch.isfinite(norms).all()), "nonfinite model or optimizer")
    return meta

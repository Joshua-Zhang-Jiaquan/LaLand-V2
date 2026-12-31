"""Strict offline CPU loading of a pinned state-loop student. Never builds a teacher."""

from dataclasses import asdict
import math
from pathlib import Path

import torch

from data import bundle_path, bundles, check, read, sha
from evaluation.long_context import digest, is_hash
from state_loop import recipe
from training import config


def _valid_replay(r):
    def nonnegative(x):
        return type(x) in (int, float) and 0 <= x < math.inf

    return (
        set(r) == {"values", "max_abs", "loss_differences"}
        and type(r["values"]) is int
        and r["values"] > 0
        and nonnegative(r["max_abs"])
        and set(r["loss_differences"])
        == {"denoise", "answers", "router", "state_loss", "objective", "grad"}
        and all(map(nonnegative, r["loss_differences"].values()))
    )


def _receipt(root, meta, arm, step, release_sha256):
    # Ordinary saves need not coincide with any of the allowed dispatch stops.
    registered = recipe.Recipe(**recipe.design(arm))
    verified = config.releases(root)
    names = [bundle_path(root, i).name for i, *_ in bundles() if i <= step]
    fixed = dict(
        recipe=registered.fixed(),
        config=asdict(recipe.preset(arm)),
        source=recipe.identity("research"),
        release_sha256=release_sha256,
        inventory=config.INVENTORY,
        screen=verified["screen"],
        long_dev=config.LONG_DEV,
        annotations=None,
        data={name: verified[name] for name in names},
        step=step,
        tokens=sum(n * b for _, n, b in config.STEPS[:step]),
        seed=42,
        world=8,
    )
    dynamic = {"hours", "pins", "best", "cost_steps", "replays"}
    check(
        set(meta) == set(fixed) | dynamic and digest({k: meta[k] for k in fixed}) == digest(fixed),
        "unregistered, blocked or inconsistent state-loop receipt",
    )
    cost = meta["cost_steps"]
    check(
        type(meta["hours"]) in (int, float)
        and 0 < meta["hours"] < math.inf
        and isinstance(cost, dict)
        and set(cost) <= {str(h) for h in registered.pin_hours if h <= meta["hours"]}
        and all(type(i) is int and 1 <= i <= step for i in cost.values())
        and digest(meta["pins"]) == digest([*registered.pin_steps, *cost.values()]),
        "invalid training clock or pins",
    )
    # Publication follows the second update of each new width. A pause at
    # its first update still carries only the previous widths' replays.
    expected = {str(k): start + 1 for k, start in enumerate(config.STARTS) if start < step}
    check(meta["replays"].keys() == expected.keys(), "wrong replay stages")
    for key, i in expected.items():
        replay = meta["replays"][key]
        check(
            type(replay["step"]) is int
            and replay["step"] == i
            and is_hash(replay["execution_sha256"])
            and len(replay["checks"]) == 8
            and all(map(_valid_replay, replay["checks"])),
            "missing replay receipt",
        )
    best = meta["best"]
    check("0" in best, "missing qualification score")
    for key, (loss, i) in best.items():
        check(
            type(loss) in (int, float)
            and 0 <= loss < math.inf
            and type(i) is int
            and 1 <= i <= step
            and str(config.STEPS[i - 1][0]) == key,
            "invalid best score cursor",
        )
    return registered


def _counters(model, optimizer, step):
    # training.train.optimizer has two disjoint groups in parameter order.
    active = [p for p in model.parameters() if p.requires_grad]
    state = optimizer["state"]
    groups = optimizer["param_groups"]
    count = sum(p.ndim < 2 for p in active)
    ids = list(range(len(active)))
    check(
        [g["params"] for g in groups] == [ids[:count], ids[count:]]
        and set(state) == set(ids)
        and bool(ids),
        "unmatched Adam state",
    )
    ordered = sorted(active, key=lambda p: p.ndim >= 2)
    for i, param in enumerate(ordered):
        entry = state[i]
        check(
            set(entry) == {"step", "exp_avg", "exp_avg_sq"}
            and all(
                entry[k].shape == param.shape and entry[k].dtype == param.dtype
                for k in ("exp_avg", "exp_avg_sq")
            ),
            "incomplete Adam state",
        )
        counter = entry["step"]
        check(
            isinstance(counter, torch.Tensor) and counter.numel() == 1 and counter.item() == step,
            "wrong Adam cursor",
        )


def _stamp(path):
    check(path.is_file() and not path.is_symlink(), "missing or redirected file")
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def load(path, root, *, arm, step, sha256, release_sha256):
    """Return the eval-mode CPU student and a case-free identity from witnessed pins."""
    path, root = Path(path), Path(root)
    check(
        arm in recipe.ROSTER
        and type(step) is int
        and recipe.schedule.STOPS[0] <= step <= len(config.STEPS)
        and path.name == f"step-{step:06d}.pt"
        and is_hash(sha256)
        and is_hash(release_sha256),
        "invalid checkpoint request",
    )
    side = path.with_suffix(".json")
    before = _stamp(path), _stamp(side)
    meta = read(side)
    check(meta.pop("sha256") == sha256 and sha(path) == sha256, "wrong payload")
    registered = _receipt(root, meta, arm, step, release_sha256)
    raw = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    check(
        set(raw) == {"meta", "model", "optimizer"} and digest(raw["meta"]) == digest(meta),
        "receipt differs from payload",
    )
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = registered.build()
    check(asdict(model.cfg) == meta["config"], "different student")
    _counters(model, raw["optimizer"], step)
    params = model.state_dict()
    check(
        params.keys() == raw["model"].keys()
        and all(
            tensor.dtype == params[key].dtype
            and tensor.shape == params[key].shape
            and all(torch.isfinite(chunk).all() for chunk in tensor.flatten().split(1 << 20))
            for key, tensor in raw["model"].items()
        ),
        "invalid weights",
    )
    model.load_state_dict(raw["model"], strict=True)
    check(before == (_stamp(path), _stamp(side)), "changed checkpoint during load")
    return model.eval().requires_grad_(False), dict(
        arm=arm,
        step=step,
        positions=meta["tokens"],
        seed=meta["seed"],
        sha256=sha256,
        release_sha256=release_sha256,
        source=meta["source"],
        recipe=digest(registered.fixed()),
        teacher=registered.teacher_sha256,
        metadata=digest(meta),
    )

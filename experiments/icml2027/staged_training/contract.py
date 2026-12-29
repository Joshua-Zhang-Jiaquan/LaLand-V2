"""Frozen source, schedule and checkpoint frontiers for ordered later training."""

from dataclasses import dataclass
from pathlib import Path
import os
import sys

import torch
from data import bundles, bundle_path, check, read, sha
from confirmation import stages
from long_training import contract as c, evidence as ev
from long_training.__main__ import verify_optimizer
from training import config

VERSION = "ordered-continuation-v1"
# long_dev131.contract authenticates all runtime imports from a6a18054ff59.
FROZEN = "3a2b789e8b5a82f6879df45526184721a8e2f013e8c5c1ca204abfb4bfa1a9bf"
WIDTHS = stages.CAPS[2:]


def sources():
    from long_dev131 import contract as preflight

    c.check_tree()
    root = Path(__file__).resolve().parents[1]
    groups = ("staged_training", "long_dev131")
    for name, mod in tuple(sys.modules.items()):
        prefix = name.split(".")[0]
        if (
            "tests" not in name.split(".")
            and prefix
            in (
                *groups,
                "long_training",
                "confirmation",
                "architecture",
                "controls",
                "training",
                "evaluation",
            )
            and getattr(mod, "__file__", None)
        ):
            check(
                Path(mod.__file__).resolve().parent == root / prefix,
                f"mixed training tree {name}",
            )
        if name in ("data", "model", "evaluate", "links"):
            check(
                Path(mod.__file__).resolve().parent == root.parent / "hl-block200",
                "mixed block source",
            )
    check(preflight.DEPENDENCIES == FROZEN, "changed a6a18054 training dependencies")
    preflight.source()
    return dict(
        frozen=FROZEN,
        **{
            group: c.digest({p.name: sha(p) for p in (root / group).glob("*.py")})
            for group in groups
        },
    )


@dataclass(frozen=True)
class Stage:
    width: int

    def __post_init__(self):
        check(type(self.width) is int and self.width in WIDTHS, "unknown later stage")

    @property
    def index(self):
        return stages.CAPS.index(self.width)

    @property
    def first(self):
        return config.STARTS[self.index]

    @property
    def replay(self):
        return self.first + 1

    @property
    def profile(self):
        return self.first + 119

    @property
    def last(self):
        return config.ENDS[self.index]

    @property
    def pins(self):
        return self.first, self.replay, self.profile, self.last

    def parts(self):
        return tuple(x for x in bundles() if self.first <= x[0] <= self.last)

    def stream(self, recipe):
        segment, group = recipe.stream.get(str(self.width), (4096, 16))
        check(segment in (2048, 4096) and 1 <= group <= 16, "unqualified stream override")
        return dict(mode="stream", segment=segment, group=group)

    def require_stop(self, until, approval):
        check(
            type(until) is int
            and (
                (until == self.profile and approval is None)
                or (until == self.last and c.is_hash(approval))
            ),
            "only profile stop or explicitly cleared stage end",
        )


def schedule_guard():
    c.schedule_guard()
    digest = stages.schedule_id()
    for width in WIDTHS:
        s = Stage(width)
        count = 2**27 // (width * c.ROWS)
        check(
            s.parts() == tuple((s.first + count * i, width, c.ROWS, count) for i in range(8))
            and s.profile < s.last
            and c.TOKENS[s.last] - c.TOKENS[s.first - 1] == 2**30,
            "stage exposure or bundle frontier changed",
        )
    check(c.TOKENS[-1] == 10**10 and s.last == len(config.STEPS), "10B schedule")
    return digest


@dataclass(frozen=True)
class Layout:
    parent16: Path
    parent65: Path
    preflight: Path
    out: Path

    def protect(self, data=None, new_plan=None):
        roots = (self.parent16, self.parent65, self.preflight, self.out)
        if data is not None:
            roots += (data,)
        for i, p in enumerate(roots):
            check(p == p.resolve(), "absolute normalized paths required")
            for q in roots[:i]:
                check(not p.is_relative_to(q) and not q.is_relative_to(p), "overlapping paths")
        if new_plan is not None:
            check(
                not any(new_plan.resolve().is_relative_to(p) for p in roots),
                "external plan required",
            )

    def home(self, index):
        return self.parent16 if index == 0 else self.parent65 if index == 1 else self.out


def publish_once(path, value):
    """Under the single-writer lock, never overwrite a committed receipt."""
    if path.exists():
        check(path.read_bytes() == c.canonical(value), "immutable receipt changed")
    else:
        tmp = path.with_suffix(".pending")
        with tmp.open("wb") as f:
            f.write(c.canonical(value))
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    return c.digest(value)


def cursor(out, step, expected):
    path = out / f"step-{step:06d}.pt"
    meta = read(path.with_suffix(".json"))
    check(
        path.is_file()
        and not path.is_symlink()
        and c.is_hash(expected)
        and expected == meta.pop("sha256") == sha(path)
        and meta["step"] == step
        and meta["tokens"] == c.TOKENS[step],
        "checkpoint digest or cursor",
    )
    return meta


def frontier(state, verified, step):
    check(
        state["data"]
        == {
            name: verified[name]
            for i, *_ in bundles()
            if i <= step
            for name in [bundle_path(Path("."), i).name]
        }
        and all(c.is_hash(x) for x in state["data"].values()),
        "changed input frontier",
    )


def required_pins(state, step):
    pins = set(state["recipe"]["pin_steps"]) | set(state["cost_steps"].values())
    pins.update((c.FIRST, c.REPLAY, c.PROFILE))
    pins.update(i for w in WIDTHS for i in Stage(w).pins if i <= step)
    return pins


def inheritance(state, stage):
    """Fields that may grow in later steps must preserve their parent prefix."""
    names = (bundle_path(Path("."), i).name for i, *_ in bundles() if i < stage.first)
    static = {
        k: state[k]
        for k in (
            "config",
            "recipe",
            "source",
            "screen",
            "inventory",
            "annotations",
            "long_dev",
            "world",
            "seed",
            "long_execution",
            "qualification_sha256",
        )
    }
    return c.digest(
        dict(
            frozen=static,
            data={name: state["data"][name] for name in names},
            cost_steps={k: v for k, v in state["cost_steps"].items() if v < stage.first},
            pins=sorted({i for i in state["pins"] if i < stage.first}),
            replays={str(i): state["replays"][str(i)] for i in range(stage.index)},
            best={k: v for k, v in state["best"].items() if int(k) < stage.index},
        )
    )


def validate_state(state, expected, step, verified, plans, approvals):
    check(
        type(step) is int
        and c.LAST < step <= config.ENDS[-1]
        and state["step"] == step
        and state["tokens"] == c.TOKENS[step]
        and all(state[k] == v for k, v in expected.items())
        and ev.finite(state["hours"])
        and state["hours"] > 0
        and set(state["replays"])
        == {str(i) for i, first in enumerate(config.STARTS) if first < step}
        and state["stage_plans"] == plans
        and state["stage_approvals"] == approvals
        and required_pins(state, step).issubset(state["pins"]),
        "wrong staged lineage or lost pins",
    )
    frontier(state, verified, step)


def restore(out, record, model, opt, recipe, expected, verified, plans, approvals):
    """Validate the complete AdamW snapshot before replacing any live moments."""
    step = record["step"]
    check(record["file"] == f"step-{step:06d}.pt", "checkpoint filename")
    meta = cursor(out, step, record["sha256"])
    validate_state(meta, expected, step, verified, plans, approvals)
    snap = torch.load(out / record["file"], map_location="cpu", weights_only=True, mmap=True)
    check(snap["meta"] == meta, "checkpoint sidecar mismatch")
    c.optimizer_boundaries(snap, model, opt, recipe, step, c.TOKENS[step])
    opt.zero_grad(set_to_none=True)
    opt.state.clear()
    model.load_state_dict(snap["model"], strict=True)
    opt.load_state_dict(snap["optimizer"])
    with torch.no_grad():
        arrays = list(model.state_dict().values()) + [
            st[k] for st in opt.state.values() for k in ("exp_avg", "exp_avg_sq")
        ]
        norms = torch.stack(
            [torch.linalg.vector_norm(x.float()) for x in arrays if x.is_floating_point()]
        )
        check(bool(torch.isfinite(norms).all()), "nonfinite checkpoint")
    return meta


def origin(paths, checkpoint, preflight, release):
    """Replay the standalone development receipt. The approved teacher is still frozen."""
    from long_dev131.verify import replay

    check(all(c.is_hash(v) for v in (checkpoint, preflight, release)), "missing origin pins")
    info = replay(
        paths.parent16,
        paths.parent65,
        paths.preflight,
        expected_sha256=preflight,
        checkpoint_sha256=checkpoint,
    )
    long_plan = read(paths.parent65 / "continuation.json")
    recipe = c.plan_recipe(paths.parent16, long_plan)
    meta = read(paths.parent65 / f"step-{c.LAST:06d}.json")
    check(
        info["passed"] is True
        and meta.get("pending") == "separate 131072 check"
        and not meta.get("blocked")
        and meta["sha256"] == checkpoint
        and info["qualification_sha256"] == meta["qualification_sha256"]
        and all(
            ev.finite(info[k]) and info[k] > 0 for k in ("previous_hours", "evaluation_gpu_hours")
        )
        and info["previous_hours"] >= meta["hours"]
        and c.is_hash(meta["release_sha256"])
        and recipe.model in ("research", "controls")
        and meta["source"] == config.identity(recipe.model)
        and all(x in meta["pins"] for x in required_pins(meta, c.LAST)),
        "65K clearance, source or billing",
    )
    ev.verify_development(recipe, info["report"], WIDTHS[0])
    base = dict(
        checkpoint_sha256=checkpoint,
        preflight_sha256=preflight,
        qualification_sha256=meta["qualification_sha256"],
        parent_release_sha256=meta["release_sha256"],
        release_sha256=release,
        inherited_gpu_hours=info["previous_hours"],
        preflight_gpu_hours=info["evaluation_gpu_hours"],
        history_sha256=sha(paths.parent65 / "training.jsonl"),
        cost_sha256=sha(paths.parent65 / "cost.jsonl"),
        long_plan_sha256=c.digest(long_plan),
        recipe_sha256=c.digest(recipe.fixed()),
        teacher_sha256=recipe.teacher_sha256,
        source=meta["source"],
    )
    return base, recipe, info["stage_prefix"]

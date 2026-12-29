"""Content-addressed preflight and immutable input ordering. No model or GPU on prepare."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re

import data
import evaluate
from data import check, sha
from evaluation import score_checkpoint as frozen
from evaluation.long_context import digest, is_hash
from finalist_dev import development, profiler, clocks


VERSION = "finalist-worker-v1"
PANEL = "214f5ce73b76a915f2a27026cdfb9a7b8d6ad7ffa026a03a56e34c53d0095dd2"
TOKENIZER = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
POLICY = "e29d3d506a35e906c5dc3d3e6ce544ecc839b36af477c6295d4dbba22f09aa15"
WORLD = 8


def _pairs(items):
    check(len(dict(items)) == len(items), "duplicate JSON key")
    return dict(items)


def _reject(_):
    raise ValueError("invalid nonfinite input")


def encode(item):
    return (
        json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def read(path, expected=None):
    check(path.is_file() and not path.is_symlink(), "missing or linked artifact")
    raw = path.read_bytes()
    if expected is not None:
        check(
            is_hash(expected) and hashlib.sha256(raw).hexdigest() == expected,
            "file digest mismatch",
        )
    item = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_reject)
    check(raw == encode(item), "noncanonical artifact encoding")
    return item


def private_dir(out):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)


def save(path, item):
    """A failure leaves the enclosing private output incomplete, never replacing old records."""
    raw = encode(item)
    with path.open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    expected = hashlib.sha256(raw).hexdigest()
    check(encode(read(path, expected)) == raw, "private readback")
    return expected


def code():
    files = {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")}
    files["clocks"] = sha(Path(clocks.__file__))
    meter = importlib.util.find_spec("controls")
    if meter and meter.origin:
        base = Path(meter.origin).parent
        for path in base.rglob("*.py"):
            if "tests" not in path.relative_to(base).parts:
                files["controls/" + str(path.relative_to(base))] = sha(path)
    return dict(
        worker=digest(files),
        loader=frozen.source_id(),
        observer=development.source_id(),
        profiler=profiler.source_id(),
    )


def fixed():
    check(
        PANEL == data.PANEL == evaluate.PANEL == profiler.PANEL
        and TOKENIZER == data.TOKENIZER == profiler.TOKENIZER
        and digest(profiler.policy()) == POLICY,
        "development-only policy changed",
    )
    return dict(
        version=VERSION,
        split="development",
        panel=PANEL,
        tokenizer=TOKENIZER,
        width=16384,
        world=WORLD,
        precision="bf16",
        serving_rank=0,
        code=code(),
    )


def _pin(path, root, expected, *, payload):
    check(is_hash(expected) and path.suffix == ".pt", "expected a pinned training checkpoint")
    # Reject legacy, pilot, transfer or unrelated arms before delegating strict source checks.
    side = data.read(path.with_suffix(".json"))
    check(
        side["sha256"] == expected
        and side.get("recipe", {}).get("model") in ("research", "controls")
        and side.get("split", "development") == "development",
        "wrong checkpoint or split",
    )
    meta, h, recipe = frozen._validate(path, root)
    check(
        side == dict(meta, sha256=h) and h == expected and recipe is not None,
        "sidecar identity changed",
    )
    if payload:
        check(sha(path) == h, "checkpoint payload mismatch")
    a = recipe.architecture
    return dict(
        arm=recipe.id,
        model=recipe.model,
        sha256=h,
        metadata=digest(meta),
        recipe=digest(meta["recipe"]),
        config=digest(meta["config"]),
        source=meta["source"],
        release=meta["release_sha256"],
        seed=meta["seed"],
        step=meta["step"],
        positions=meta["tokens"],
        hours=meta["hours"],
        size=a["size"],
        decoder=a["decoder"],
        family=a.get("family"),
        copy_dim=a.get("copy_dim", 0),
    )


def layout(items):
    check(type(items) is list and 1 <= len(items) <= 8, "one to eight checkpoint arguments")
    arms = {}
    used = set()
    for i, r in enumerate(items):
        check(
            set(r)
            == {
                "arm",
                "model",
                "sha256",
                "metadata",
                "recipe",
                "config",
                "source",
                "release",
                "seed",
                "step",
                "positions",
                "hours",
                "size",
                "decoder",
                "family",
                "copy_dim",
            }
            and re.fullmatch("[a-z0-9][a-z0-9-]{1,36}", r["arm"])
            and r["model"] in ("controls", "research")
            and r["size"] == "200m"
            and r["decoder"] in ("ar", "diffusion")
            and r["copy_dim"] in (0, 64)
            and (
                (
                    r["model"] == "controls"
                    and r["family"] in ("dense", "window", "linear", "sparse", "hybrid")
                    and r["decoder"] == "ar"
                    and r["copy_dim"] == 0
                )
                or (r["model"] == "research" and r["family"] is None)
            )
            and type(r["step"]) is int
            and clocks.SCREEN < r["step"] <= clocks.END
            and r["positions"] == r["step"] * clocks.PER_STEP
            and r["seed"] == 42
            and clocks.positive(r["hours"])
            and all(
                is_hash(r[k])
                for k in ("source", "sha256", "recipe", "config", "metadata", "release")
            ),
            "ineligible development checkpoint",
        )
        arm = r["arm"]
        if arm not in arms:
            check(len(arms) < 4 and r["sha256"] not in used, "too many arms or repeated checkpoint")
            arms[arm] = dict(gpu_hours=i, positions=i if r["step"] == clocks.END else None)
        else:
            entry = arms[arm]
            j = entry["gpu_hours"]
            prev = items[j]
            identical = prev == r
            check(
                i == j + 1
                and r["step"] == clocks.END
                and all(
                    prev[k] == r[k]
                    for k in (
                        "config",
                        "recipe",
                        "release",
                        "source",
                        "model",
                        "family",
                        "decoder",
                        "copy_dim",
                    )
                )
                and (
                    identical
                    or (
                        prev["step"] < r["step"]
                        and prev["hours"] < r["hours"]
                        and r["sha256"] not in used
                    )
                ),
                "expected earlier cost then matching terminal checkpoint",
            )
            entry["positions"] = j if identical else i
        used.add(r["sha256"])
    check(all(m["positions"] is not None for m in arms.values()), "missing terminal checkpoint")
    return arms


def indices(plan):
    return sorted({i for mapping in plan["arms"].values() for i in mapping.values()})


def validate(plan):
    stable = fixed()
    check(
        set(plan) == set(stable) | {"items", "arms", "manifest", "workload"}
        and all(plan[k] == value for k, value in stable.items())
        and profiler.validate(plan["manifest"]) == plan["workload"]
        and layout(plan["items"]) == plan["arms"],
        "wrong plan, release, workload or development split",
    )
    return plan


def load_plan(path, expected):
    check(is_hash(expected), "expected an independent plan commitment")
    return validate(read(path, expected))


def inspect(paths, pins, root, workload, *, prepare):
    check(
        1 <= len(paths) == len(pins) <= 8 and is_hash(workload),
        "checkpoint/digest count or workload",
    )
    settings = fixed()
    # The sole panel source is the original fixed development reader. No path override.
    panel = evaluate.panel(root)
    manifest = profiler.workload(panel)
    check(
        profiler.validate(manifest) == workload
        and sha(root.parent / "hl-next16/raw/tokenizer.json") == TOKENIZER,
        "unregistered development workload or tokenizer",
    )
    items = [_pin(p, root, h, payload=prepare) for p, h in zip(paths, pins, strict=True)]
    plan = dict(**settings, items=items, arms=layout(items), manifest=manifest, workload=workload)
    # Skipped duplicate arguments must still denote exactly the same committed bytes.
    if not prepare:
        for i, path in enumerate(paths):
            if i not in indices(plan):
                check(sha(path) == pins[i], "duplicated endpoint payload mismatch")
    return plan, panel


def prepare(paths, pins, root, workload, out):
    plan, _ = inspect(paths, pins, root, workload, prepare=True)
    private_dir(out)
    return save(out / "plan.json", plan)


def model_identity(row, ident, source):
    check(
        set(ident)
        == {
            "arm",
            "model",
            "positions",
            "step",
            "seed",
            "parameters",
            "copy_dim",
            "source",
            "sha256",
            "evaluator",
        }
        and all(
            ident[k] == row[k]
            for k in ("arm", "model", "positions", "step", "seed", "copy_dim", "source", "sha256")
        )
        and ident["evaluator"] == source
        and type(ident["parameters"]) is int
        and abs(ident["parameters"] / 199635840 - 1) <= 0.02,
        "loaded model differs from the frozen plan",
    )

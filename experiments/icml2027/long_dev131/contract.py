"""Read-only admission for the final checkpoint of the approved 65K worker."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import links
from data import check, read, sha
from confirmation import stages
from long_training import contract as c, evidence as ev, policy
from long_training.__main__ import reviewed, verify_optimizer
from training import train

VERSION = "long-dev131-v1"
COMMIT = "a6a18054ff597267c6733697a288ba8bbdee336cf71218d066809ad12dcbc501"
DEPENDENCIES = "3a2b789e8b5a82f6879df45526184721a8e2f013e8c5c1ca204abfb4bfa1a9bf"
WIDTH = 131072
CHECKPOINT = "step-010882.pt"
BOUNDARY = "dev-10882.json"
REPORT = "gate-131072-10882.json"
CHILD_FILES = (
    "continuation.json",
    "qualification-65536.json",
    "latest.json",
    "status",
    "run.json",
    "step-010882.json",
    BOUNDARY,
    "training.jsonl",
    "cost.jsonl",
)
PINS = ("continuation_sha256", "qualification_sha256", "checkpoint_sha256", "dev_sha256")


def source():
    """Verify immutable dependencies by content, including on a git-free deployment."""
    c.check_tree()
    c.schedule_guard()
    base = Path(c.__file__).resolve().parents[2]
    packages = base / "icml2027"
    block = base / "hl-block200"
    check(
        Path(stages.__file__).resolve() == packages / "confirmation/stages.py"
        and Path(links.__file__).resolve() == block / "links.py",
        "mixed evaluation packages",
    )
    files = [block / name for name in ("data.py", "model.py", "links.py", "evaluate.py")]
    files += [packages / "confirmation" / name for name in ("__init__.py", "stages.py")]
    for name in ("long_training", "training", "controls", "architecture", "evaluation"):
        files.extend((packages / name).glob("*.py"))
    check(
        c.digest({str(p.relative_to(base)): sha(p) for p in files}) == DEPENDENCIES,
        "dependency differs from the approved 65K release",
    )
    return c.digest({p.name: sha(p) for p in Path(__file__).parent.glob("*.py")})


def _regular(root, name):
    p = root / name
    check(p.is_file() and not p.is_symlink(), "missing or redirected receipt")
    return p


def _ledger(child, plan, meta, boundary):
    prefix = hashlib.sha256()
    with (child / "training.jsonl").open("rb") as f:
        for _ in range(c.BASE):
            prefix.update(f.readline())
        for _ in range(c.BASE, c.LAST):
            last = f.readline()
        check(
            f.read() == b"" and prefix.hexdigest() == plan["files"]["training.jsonl"],
            "uncommitted history or changed parent timeline",
        )
    row = json.loads(last)
    check(
        row["dev_metric"] == "causal"
        and row["dev"] == boundary["causal"]
        and row["hours"] == boundary["hours"] == meta["hours"],
        "unlinked 65K development score",
    )
    costs = [json.loads(line) for line in (child / "cost.jsonl").read_text().splitlines()]
    check(
        costs
        and all(ev.finite(r["hours"]) and c.BASE <= r["step"] <= c.LAST for r in costs)
        and costs[-1]["step"] == c.LAST
        and costs[-1]["event"] == "exit"
        and max(r["hours"] for r in costs) >= meta["hours"],
        "missing terminal billing",
    )
    events = [r["event"] for r in costs if r["step"] == c.LAST]
    check(
        "checkpoint" in events and "restored" in events[events.index("checkpoint") + 1 :],
        "unverified final restore",
    )
    return max(r["hours"] for r in costs)


def _stage_row(folder, index, timed, report, checkpoint):
    width = stages.CAPS[index]
    row = dict(
        width=width,
        step=stages.EXPECTED_ENDS[index],
        positions=c.TOKENS[stages.EXPECTED_ENDS[index]],
        checkpoint=checkpoint,
        development=report,
        profile=read(folder / f"profile-{width}.json"),
        execution_sha256=sha(folder / f"execution-{width}.json"),
        replay=read(folder / f"replay-{width}.json"),
        measurements=timed,
    )
    check(stages._profile(row, index)["safe_headroom"], "unsafe stage qualification")
    return row


def checked_native(recipe, raw, width, *, boundary=False):
    """Replay the native research or control reduction and linked-development inventory."""
    api = ev.verify_development(recipe, raw, width)
    common = api.aggregate([dict(raw, world=1, rank=0)])
    common["world"] = c.WORLD
    extras = {"linked"}
    if boundary:
        extras.update({"gate_65536", "requires_131072", "hours", "promotion"})
    check(
        common == {k: v for k, v in raw.items() if k not in extras}, "unexpected development fields"
    )
    linked = raw["linked"]
    check(
        linked["oracle"] is False
        and linked.get("head_off", False) is False
        and linked["decoder"] == raw["decoder"]
        and linked["region_metric"] == raw["region_metric"],
        "unregistered linked intervention",
    )
    scorer = train.development_api(recipe)[1]
    rebuilt = scorer.linked_aggregate(
        [dict(linked, rank=i, records=linked["records"][i :: c.WORLD]) for i in range(c.WORLD)]
    )
    check(rebuilt == linked, "unverified linked development report")
    stages._reconstruct(raw, width)
    return common, rebuilt


@dataclass
class Context:
    plan: dict
    recipe: object
    meta: dict
    training: dict
    refs: tuple
    previous: dict
    boundary: dict


def inspect(
    parent16, out65, *, continuation_sha256, qualification_sha256, checkpoint_sha256, dev_sha256
):
    """Do not call training admission here. That procedure may rewrite recovery records."""
    observer = source()
    pins = dict(
        continuation_sha256=continuation_sha256,
        qualification_sha256=qualification_sha256,
        checkpoint_sha256=checkpoint_sha256,
        dev_sha256=dev_sha256,
    )
    check(all(c.is_hash(v) for v in pins.values()), "independent boundary pins required")
    parent, child = Path(parent16).resolve(), Path(out65).resolve()
    check(not child.is_relative_to(parent) and not parent.is_relative_to(child), "nested receipts")
    files = {name: sha(_regular(child, name)) for name in CHILD_FILES}
    _regular(child, CHECKPOINT)
    training = read(child / "continuation.json")
    meta = read(child / "step-010882.json")
    check(
        c.digest(training) == continuation_sha256
        and files["qualification-65536.json"] == qualification_sha256
        and files[BOUNDARY] == dev_sha256
        and training == meta["long_execution"]
        and read(child / "latest.json")
        == dict(step=c.LAST, file=CHECKPOINT, sha256=checkpoint_sha256)
        and meta.pop("sha256") == checkpoint_sha256
        and (child / "status").read_text().strip() == "awaiting separate 131K review"
        and meta.get("pending") == "separate 131072 check"
        and not meta.get("blocked")
        and meta["qualification_sha256"] == qualification_sha256,
        "wrong committed checkpoint, status or qualification",
    )
    boundary = read(child / BOUNDARY)
    check(
        boundary["gate_65536"] is True
        and boundary["requires_131072"] is True
        and boundary["promotion"] is False,
        "65K boundary not eligible",
    )
    # Verify the original parent ledger, replay, cost profile and approved AdamW cursor.
    reviewed(parent, child, training, qualification_sha256)
    recipe = c.plan_recipe(parent, training)
    start = read(parent / "step-008834.json")
    profile = read(child / f"step-{c.PROFILE:06d}.json")
    base = {
        k: start[k]
        for k in (
            "recipe",
            "seed",
            "world",
            "config",
            "inventory",
            "screen",
            "annotations",
            "source",
            "long_dev",
        )
    }
    base.update(long_execution=training, release_sha256=profile["release_sha256"])
    run = read(child / "run.json")
    check(
        c.is_hash(base["release_sha256"])
        and run["requested"] == c.LAST
        and all(run[k] == v for k, v in base.items())
        and meta["replays"] == profile["replays"]
        and meta["replays"]["0"] == start["replays"]["0"]
        and all(c.is_hash(v) for v in meta["data"].values())
        and all(
            meta["data"][k] == v for prior in (start, profile) for k, v in prior["data"].items()
        ),
        "changed release, parent or stage identity",
    )
    # The independent checkpoint pin binds the release digests. Validate their
    # complete scheduled key set without opening any training corpus or shard.
    c.validate_meta(meta, base, c.LAST, meta["data"])
    verify_optimizer(child, recipe, c.LAST)
    timed = ev.timeline(child, c.LAST, recipe)
    hours = _ledger(child, training, meta, boundary)
    refs = ev.references(parent, recipe)
    stages._reconstruct(refs[0], 16384)
    check(stages._gate(refs[1], 16384, [refs[0]])["passed"], "failed 16K gate")
    checked_native(recipe, boundary, policy.WIDTH, boundary=True)
    check(stages._gate(boundary, policy.WIDTH, refs)["passed"], "failed 65K development replay")
    previous = _stage_row(parent, 0, timed[:120], refs[1], training["parent_sha256"])
    current = _stage_row(child, 1, timed[120:], boundary, checkpoint_sha256)
    plan = dict(
        protocol=VERSION,
        commit=COMMIT,
        dependencies=DEPENDENCIES,
        observer=observer,
        schedule=stages.schedule_id(),
        width=WIDTH,
        split="development",
        world=c.WORLD,
        step=c.LAST,
        positions=c.TOKENS[c.LAST],
        release_sha256=base["release_sha256"],
        files=files,
        previous_hours=hours,
        **pins,
    )
    return Context(plan, recipe, meta, training, refs, previous, current)


def checked(parent16, out65, plan):
    ctx = inspect(parent16, out65, **{k: plan[k] for k in PINS})
    check(ctx.plan == plan, "changed observer, lineage or boundary evidence")
    return ctx

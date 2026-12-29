"""Recover the missing public fields from authenticated, in-memory training receipts."""

import hashlib
import math
from pathlib import Path
import re

from data import bundle_path, bundles, check
from evaluation.diagnose import SCREEN as SCREEN_RELEASE
from evaluation.long_context import digest, is_hash
from training.config import Recipe, INVENTORY, LONG_DEV
from . import clocks, development


def variant(recipe):
    """Separate model and objective identity from seed, operator policy and run tags."""
    return digest(
        {
            k: v
            for k, v in recipe.items()
            if k not in ("id", "seed", "steps", "pin_steps", "pin_hours", "policy", "stream")
        }
    )


def order_id(releases):
    schedule = [(i, bundle_path(Path("."), i).name, n, b, count) for i, n, b, count in bundles()]
    hashes = [releases[name] for _, name, *_ in schedule]
    check(
        len(releases) == len(schedule) == 111
        and all(is_hash(h) for h in hashes)
        and hashlib.sha256("".join(hashes).encode()).hexdigest() == INVENTORY
        and releases["screen"] == SCREEN_RELEASE,
        "unverified release order",
    )
    return digest(
        dict(
            protocol="ordered-finalist-inputs-v1",
            seed=42,
            steps=clocks.END,
            bundles=[
                [*row, h] for row, h in zip(schedule, hashes, strict=True) if row[0] <= clocks.END
            ],
        )
    )


def _teacher(recipe, teacher):
    expected = recipe.get("teacher_sha256")
    if expected is None:
        check(teacher is None, "unexpected teacher")
        return 0.0
    check(
        teacher is not None
        and teacher["sha256"] == expected
        and is_hash(expected)
        and teacher["world"] == 8
        and teacher["step"] == 128
        and teacher["tokens"] == 128 * clocks.PER_STEP
        and teacher["inventory"] == INVENTORY
        and teacher["long_dev"] == LONG_DEV
        and clocks.positive(teacher["hours"]),
        "missing pinned teacher preparation",
    )
    # Teacher forward time is already in each continuation's own clock.
    return teacher["hours"]


def cursor(meta, releases):
    order = order_id(releases)
    step = meta["step"]
    expected = {
        bundle_path(Path("."), i).name: releases[bundle_path(Path("."), i).name]
        for i, *_ in bundles()
        if i <= step
    }
    check(
        type(step) is int
        and clocks.SCREEN <= step <= clocks.END
        and meta["tokens"] == step * clocks.PER_STEP
        and meta["seed"] == 42
        and meta["world"] == 8
        and is_hash(meta["source"])
        and is_hash(meta["sha256"])
        and is_hash(meta["release_sha256"])
        and meta["inventory"] == INVENTORY
        and meta["long_dev"] == LONG_DEV
        and meta["screen"] == SCREEN_RELEASE
        and meta["data"] == expected
        and clocks.positive(meta["hours"]),
        "unverified training receipt",
    )
    cfg = meta["recipe"]
    rule = Recipe(steps=step, **cfg)
    a = cfg["architecture"]
    family = a.get("family")
    decoder = a["decoder"]
    rounds = a.get("rounds", 1)
    check(
        rule.fixed() == cfg
        and cfg["seed"] == 42
        and cfg["model"] in ("research", "controls")
        and (cfg["model"] == "controls") == bool(family)
        and a["size"] == "200m"
        and all(meta["config"].get(k) == v for k, v in a.items() if k != "size")
        and type(rounds) is int
        and rounds in (1, 2, 4)
        and (rounds == 1 or a.get("refinement") in ("deterministic", "diffusion"))
        and clocks.SCREEN in cfg["pin_steps"],
        "unstable model or exposure",
    )
    return dict(
        id=cfg["id"],
        seed=42,
        source=meta["source"],
        release=meta["release_sha256"],
        variant=variant(cfg),
        architecture=digest(meta["config"]),
        recipe=digest(cfg),
        family=family,
        decoder=decoder,
        rounds=rounds,
        teacher=cfg["teacher_sha256"],
        inventory=INVENTORY,
        order=order,
    )


def _qualification(profile, recipe):
    p, replay = profile["profile"], profile["replay"]
    check(
        p["stage"] == 0
        and p["width"] == 16384
        and p["warmup"] == 20
        and p["measured"] == 100
        and p["first"] == 21
        and p["last"] == 120
        and clocks.positive(p["training_throughput"])
        and 0 < p["peak_board_fraction"] < 1
        and profile["cost"]["world"] == 8
        and replay["step"] == 2
        and is_hash(replay["execution_sha256"])
        and len(replay["checks"]) == 8
        and all(x["values"] > 0 and math.isfinite(x["max_abs"]) for x in replay["checks"]),
        "unverified screen qualification",
    )
    mass = profile["cost"].get("mass_audit")
    if recipe["model"] == "research" and recipe["architecture"]["correction"] in (
        "subtract",
        "surviving",
    ):
        check(mass is not None and mass["coordinates"] > 0, "missing subtraction audit")
    return p["peak_board_fraction"] < 0.968 and (
        mass is None or all(mass[k] == 0 for k in ("nonfinite", "flagged"))
    )


def snapshot(report, meta, releases, *, expected_report, teacher=None):
    """Consume ops.report.research and the exact same endpoint's training.audit.receipt."""
    check(digest(report) == expected_report, "changed operations report")
    sig = cursor(meta, releases)
    step = meta["step"]
    receipt = report["receipt"]
    check(
        step in (clocks.SCREEN, clocks.END)
        and report["step"] == step
        and report["positions"] == meta["tokens"]
        and report["seed"] == 42
        and report["world"] == 8
        and report["split"] == "development"
        and report["status"] == "complete"
        and report["checkpoint"] == meta["sha256"]
        and report["source"] == sig["source"]
        and report["recipe"] == meta["recipe"]
        and receipt["release"] == sig["release"]
        and receipt["id"] == sig["id"]
        and is_hash(receipt["spec"])
        and re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", receipt["commit"])
        and clocks.positive(receipt["scheduler_gpu_hours"])
        and receipt["attempts"] >= 1
        and clocks.positive(report["trainer_gpu_hours"])
        and report["trainer_gpu_hours"] >= meta["hours"],
        "unmatched or partial operations report",
    )
    check(
        0 < report["trainable"] <= report["params"]
        and abs(report["params"] / 199635840 - 1) <= 0.02
        and (report["teacher_params"] > 0) == bool(sig["teacher"]),
        "incorrect parameter count",
    )
    (profile,) = report["profiles"]
    check(profile["replay"] == meta["replays"]["0"], "unmatched replay")
    qualified = _qualification(profile, meta["recipe"])
    intervals = report["intervals"]
    points = {}
    start = 1
    for interval in intervals:
        k = interval["last"]
        check(
            interval["first"] == start
            and start <= k <= step
            and interval["positions"] == k * clocks.PER_STEP
            and clocks.positive(interval["train_seconds"]),
            "missing or overlapping intervals",
        )
        start = k + 1
        points[str(k)] = digest(interval)
    check(
        intervals[-1]["last"] == step and set(map(str, range(128, step + 1, 128))) <= set(points),
        "incomplete interval timeline",
    )
    score = development.scores(
        intervals[-1]["development"],
        family=sig["family"],
        decoder=sig["decoder"],
        training=True,
    )
    return dict(
        **sig,
        status="complete",
        qualified=qualified,
        checkpoint=meta["sha256"],
        step=step,
        positions=meta["tokens"],
        hours=meta["hours"],
        teacher_hours=_teacher(meta["recipe"], teacher),
        exit_hours=report["trainer_gpu_hours"],
        scheduler_hours=receipt["scheduler_gpu_hours"],
        commit=receipt["commit"],
        attempts=receipt["attempts"],
        params=report["params"],
        trainable=report["trainable"],
        aggregate=expected_report,
        receipt=digest(meta),
        intervals=points,
        profile=digest({k: profile[k] for k in ("profile", "replay", "cost")}),
        score=score,
    )

"""Private, seed-fixed development tickets and evidence checks."""

import json
import math

from data import read, sha
from evaluation.long_context import digest, is_hash
from ops import controller as ops
from training import audit, config
from cycle_three import campaign as prior
from . import layout, train, replay
from .campaign import (
    VERSION,
    phase,
    SEED,
    MINIMUM_HOURS,
    TARGET,
    ROSTER,
    STOPS,
    identity,
    Recipe,
    design,
    require,
    counted_hours,
)
from .operator import shared


def verify_parent(private):
    results = {}
    for arm in ROSTER:
        rid = prior.design(arm, 2048)["id"]
        source = private / "ledger" / rid / "003"
        closed = read(source / "closed.json")
        out = private / "results" / rid
        cursor = read(out / "latest.json")
        report = read(out / "dev-2048.json")
        require(
            closed["job_id"] == read(source / "receipt.json")["job_id"]
            and closed["status"] == "job_succeeded"
            and cursor["step"] == 2048
            and cursor["sha256"] == read(source / "transferred.json")["step-002048.pt"]
            and report["panel"] == prior.layout.PANEL != layout.PANEL
            and read(source / "config.json") == prior.design(arm, 2048),
            "unverified predecessor",
        )
        results[arm] = digest(report)
    return results


def charges(private, pilot, cfg, commit):
    rid = cfg.id
    elapsed = 0
    history = sorted((private / "ledger" / rid).glob("*/request.json"))
    require(history, "no allocations")
    for i, path in enumerate(history, 1):
        work = path.parent
        remote = shared(pilot) / "ledger" / rid / work.name
        m = read(work / "manifest.json")
        spec = read(work / "spec.json")
        ticket = read(private / "locks" / VERSION / (m["iterative_review"] + ".json"))
        closed = read(work / "closed.json")
        require(
            digest(ticket) == m["iterative_review"]
            and work.name == f"{i:03d}"
            and ticket["attempts"][rid] == work.name
            and ticket["recipes"][rid] == digest(spec["config"])
            and ticket["minutes"][rid] == spec["minutes"]
            and ticket["commit"] == m["commit"] == commit
            and ticket["release"]
            == m["release"]
            == sha(private / "release" / commit / "files.sha256")
            and m["spec"] == sha(work / "spec.json")
            and all(
                sha(remote / file) == sha(work / file)
                for file in ("config.json", "spec.json", "manifest.json")
            )
            and spec["phase"] == m["phase"] == phase(spec["config"]["steps"])
            and Recipe(**spec["config"]).fixed() == cfg.fixed()
            and closed["job_id"] == read(work / "receipt.json")["job_id"]
            and closed["status"] == "job_succeeded"
            and int(closed["running_time_ms"]) > 0
            and (remote / "exit").read_text().split()[0] == "0",
            "unreconciled allocation",
        )
        elapsed += int(closed["running_time_ms"])
    return elapsed * 8 / 3600000


def inspect(private, pilot, arm, commit):
    rid = design(arm)["id"]
    out = shared(pilot) / "results" / rid
    require(
        out.resolve() == out and (private / "results" / rid).resolve() == out,
        "untracked results directory",
    )
    latest = read(out / "latest.json")
    step = latest["step"]
    run = audit.metadata(out)
    cfg = Recipe(**design(arm, run["requested"]))
    hours = charges(private, pilot, cfg, commit)
    meta = audit.receipt(out, step)
    status = (out / "status").read_text().strip()
    require(
        status in ("complete", "paused at checkpoint", "held at development gate")
        and (
            (step == cfg.steps and status != "paused at checkpoint")
            or (step < cfg.steps and status == "paused at checkpoint")
        )
        and latest == dict(file=f"step-{step:06d}.pt", step=step, sha256=meta["sha256"])
        and meta["recipe"] == run["recipe"] == cfg.fixed()
        and meta["source"] == run["source"] == identity("research")
        and meta["seed"] == run["seed"] == SEED
        and meta["release_sha256"]
        == run["release_sha256"]
        == sha(private / "release" / commit / "files.sha256")
        and meta["world"] == run["world"] == 8
        and 0 < meta["hours"] <= hours
        # AR and lexical retrieval freeze time.weight and router.{q,k}.weight.
        and run["params"] == 200_693_283
        and run["trainable"] == 200_526_883,
        "unverified endpoint",
    )
    with (out / "training.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    require(len(rows) == step, "incomplete update log")
    updates = counted_hours(rows)
    require(updates <= meta["hours"], "update clock exceeds observed runtime")
    measured = train.profile(out)
    boundary = replay.last_milestone(step)
    dev = read(out / f"dev-{boundary}.json")
    if boundary <= config.ENDS[0]:
        require(layout.cases(dev) == layout.commitment(pilot), "panel mismatch")
        layout.summary(dev)
    require(math.isfinite(dev["causal"]) and dev["causal"] > 0, "invalid development score")
    passed = status == "complete" and not meta.get("blocked")
    if step in config.ENDS:
        passed = passed and dev.get("promotion") is True
    return dict(
        step=step,
        positions=meta["tokens"],
        update_hours=updates,
        trainer_hours=meta["hours"],
        scheduler_hours=hours,
        passed=passed,
        status=status,
        parameters=run["params"],
        width=measured["width"],
        positions_per_second=measured["training_throughput"],
        peak_board_fraction=max(r["peak_board_fraction"] for r in rows),
        evidence_step=boundary,
        full=dev["causal"],
        short=dev["metrics"]["short"]["nll"],
        net={d: dev["domains"][d]["net"] for d in ("english", "chinese")},
        region={d: dev["domains"][d]["region_hit"] for d in ("english", "chinese")},
    )


def prepare(private, pilot, commit, arms, steps, minutes):
    require(
        is_hash(commit)
        and ops.git("rev-parse", "HEAD") == commit
        and steps in STOPS
        and 1 <= len(arms) <= 4
        and set(arms) <= set(ROSTER)
        and len(set(arms)) == len(arms)
        and type(minutes) is int
        and 15 <= minutes <= 2880,
        "unexpected development wave",
    )
    ticket = dict(
        version=VERSION,
        commit=commit,
        release=sha(private / "release" / commit / "files.sha256"),
        source=identity("research"),
        prior=verify_parent(private),
        panel=layout.PANEL,
        cases=layout.commitment(pilot),
        suffixes=layout.commitment(pilot, False),
        seed=SEED,
        target_positions=TARGET,
        minimum_hours=MINIMUM_HOURS,
        recipes={},
        attempts={},
        minutes={},
        cursors={},
        profiles={},
        scores={},
        canonical={},
    )
    configs = {}
    for arm in arms:
        config_row = design(arm, steps)
        cfg = Recipe(**config_row)
        rid = cfg.id
        previous = sorted((private / "ledger" / rid).glob("*/request.json"))
        ticket["attempts"][rid] = f"{len(previous)+1:03d}"
        ticket["recipes"][rid] = digest(config_row)
        ticket["minutes"][rid] = minutes
        configs[rid] = config_row
        if previous:
            evidence = inspect(private, pilot, arm, commit)
            cursor = evidence["step"]
            require(
                (evidence["passed"] or evidence["status"] == "paused at checkpoint")
                and next(s for s in STOPS if s > cursor) == steps,
                "unsatisfied boundary",
            )
            out = private / "results" / rid
            ticket["profiles"][rid] = digest(train.profile(out))
            ticket["cursors"][rid] = digest(read(out / "latest.json"))
            ticket["scores"][rid] = digest(read(out / f"dev-{replay.last_milestone(cursor)}.json"))
            if cursor >= 8834:
                ticket["canonical"][rid] = digest(read(out / "canonical-8834.json"))
        else:
            require(steps == 120, "hardware qualification first")
        train.preflight(cfg, private / "results", ticket)
    return dict(ticket=ticket, configs=configs, review=digest(ticket))

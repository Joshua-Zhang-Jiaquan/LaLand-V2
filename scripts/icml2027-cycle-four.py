"""Admit one bounded, continuously checked development wave. Never opens sealed data."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import time

from cycle_four.campaign import (
    VERSION,
    ROSTER,
    STOPS,
    MINIMUM_HOURS,
    TARGET,
    design,
    require,
    decision,
)
from cycle_four.operator import execute, mirror, shared
from cycle_four.review import inspect, prepare
from data import read
from dispatch_guard import admission
from evaluation.long_context import digest
from ops import controller as ops
from phase_c_handoff.operator import capacity


def emit(event, **values):
    print(json.dumps(dict(event=event, **values), sort_keys=True, allow_nan=False), flush=True)


def reconcile(private, pilot):
    with (private / "dispatch.lock").open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with admission.installed(private):
            return capacity(private, read(pilot / "request-003.json"), pilot)


def progress(private, pilot, arms):
    result = {}
    for arm in arms:
        rid = design(arm)["id"]
        requests = sorted((private / "ledger" / rid).glob("*/request.json"))
        if not requests:
            result[arm] = dict(attempt=None)
            continue
        work = requests[-1].parent
        out = shared(pilot) / "results" / rid
        status = (out / "status").read_text().strip() if (out / "status").exists() else "pending"
        record = dict(
            attempt=work.name, status=status, requested=read(work / "config.json")["steps"]
        )
        if (work / "closed.json").exists():
            record["scheduler"] = read(work / "closed.json")["status"]
        if (out / "training.jsonl").exists():
            lines = (out / "training.jsonl").read_bytes().splitlines(keepends=True)
            rows = [json.loads(line) for line in lines if line.endswith(b"\n")]
            if rows:
                record.update(
                    step=rows[-1]["step"],
                    positions=rows[-1]["tokens"],
                    update_hours=sum(r["seconds"] for r in rows) * 8 / 3600,
                )
        result[arm] = record
    return result


def proposal(private, pilot, commit, arms, steps, minutes):
    batch = prepare(private, pilot, commit, arms, steps, minutes)
    ticket, pin = batch["ticket"], batch["review"]
    require(digest(ticket) == pin, "changed proposal")
    folder = private / "locks" / VERSION
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = folder / (pin + ".json")
    if not path.exists():
        ops.save(path, ticket, True)
    require(read(path) == ticket, "ticket mismatch")
    for cfg in batch["configs"].values():
        preview = execute(private, pilot, pin, cfg, minutes, dispatch=False)
        require(not preview["dispatched"] and preview["spec"]["config"] == cfg, "preview mismatch")
    emit(
        "reviewed",
        review=pin,
        arms=arms,
        steps=steps,
        minutes=minutes,
        minimum_update_hours=MINIMUM_HOURS,
        positions_per_model=TARGET,
    )
    return batch


def submit(private, pilot, batch):
    # A failed call can still have reached the scheduler. Never retry CreateJob.
    for rid, cfg in batch["configs"].items():
        result = execute(
            private, pilot, batch["review"], cfg, batch["ticket"]["minutes"][rid], dispatch=True
        )
        emit(
            "submitted", arm=cfg["arm"], before=result["committed_before"], status=result["status"]
        )


def monitor(private, pilot, arms, steps):
    expected = {}
    for arm in arms:
        rid = design(arm)["id"]
        path = sorted((private / "ledger" / rid).glob("*/request.json"))[-1]
        require(read(path.parent / "config.json") == design(arm, steps), "wrong monitored request")
        expected[rid + "/" + path.parent.name] = arm
    last = None
    while True:
        state = reconcile(private, pilot)
        statuses = {arm: state["states"][key]["status"] for key, arm in expected.items()}
        info = progress(private, pilot, arms)
        if info != last or all(s in ops.TERMINAL for s in statuses.values()):
            emit(
                "progress",
                allocation=statuses,
                committed=state["committed"],
                charged_and_reserved=state["charged_and_reserved"],
                progress=info,
            )
        last = info
        if all(s in ops.TERMINAL for s in statuses.values()):
            require(set(statuses.values()) == {"job_succeeded"}, "unresolved worker failure")
            return
        time.sleep(120)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=["stage", "preview", "dispatch", "monitor", "inspect", "progress"]
    )
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--steps", type=int, choices=STOPS)
    p.add_argument("--minutes", type=int)
    p.add_argument("--review")
    p.add_argument("--arms", nargs="+", choices=ROSTER, default=ROSTER)
    a = p.parse_args()
    private, pilot = a.private.resolve(), a.pilot.resolve()
    commit = ops.git("rev-parse", "HEAD")
    require(ops.git("status", "--porcelain", "--untracked-files=no") == "", "dirty release")
    if a.action == "stage":
        state = reconcile(private, pilot)
        path = ops.freeze(private, commit)
        mirror(private, pilot, commit)
        emit(
            "staged",
            commit=commit,
            release=ops.digest(path / "files.sha256"),
            committed=state["committed"],
            charged_and_reserved=state["charged_and_reserved"],
        )
    elif a.action == "progress":
        emit("observed", progress=progress(private, pilot, a.arms))
    elif a.action in ("preview", "dispatch"):
        batch = proposal(private, pilot, commit, a.arms, a.steps, a.minutes)
        if a.action == "dispatch":
            require(batch["review"] == a.review, "preview required")
            submit(private, pilot, batch)
    else:
        if a.action == "monitor":
            monitor(private, pilot, a.arms, a.steps)
        records = {arm: inspect(private, pilot, arm, commit) for arm in a.arms}
        emit("verified", records=records, round=decision(records))


if __name__ == "__main__":
    main()

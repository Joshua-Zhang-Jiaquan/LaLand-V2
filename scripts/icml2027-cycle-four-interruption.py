"""Read-only review of the simultaneous 65K interruption. Never submit jobs.

Use the pinned b457a51 worker imports. Verify all model and optimizer tensors,
the exact credited prefix and the logged tail separately before any restart.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch
from cycle_four import campaign as c, train, replay
from cycle_four.operator import shared
from cycle_four.model import preset
from data import read, sha
from evaluation.long_context import digest
from ops import controller as ops
from training import audit, config
from training.train import optimizer

PIN = "b457a518c53ae94f348bb982093d28309fcd2ef0ed5f713af8e93ba999b1a92d"
TICKET = "e077d3343afdda2650d8978e7c4aaceabfe89de322bb3822094d0cb19518b4e7"
STEP = 9728
QUALIFIED = 8954
STOP = 10882


def check_adam(path, meta, recipe):
    data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    c.require(
        data["meta"] == {k: v for k, v in meta.items() if k != "sha256"},
        "wrong serialized metadata",
    )
    with torch.device("meta"):
        net = recipe.build()
    net.load_state_dict(data["model"], strict=True, assign=True)
    c.require(
        all(torch.isfinite(v).all() for v in net.state_dict().values()),
        "nonfinite model",
    )
    opt = optimizer(net, False)
    opt.load_state_dict(data["optimizer"])
    active = [p for p in net.parameters() if p.requires_grad]
    c.require(len(active) > 0 and set(active) == set(opt.state), "incomplete optimizer")
    for p in active:
        state = opt.state[p]
        c.require(
            state["step"].numel() == 1 and state["step"].item() == STEP,
            "wrong Adam counter",
        )
        for key in ("exp_avg", "exp_avg_sq"):
            moment = state[key]
            c.require(
                moment.shape == p.shape
                and moment.dtype == p.dtype
                and torch.isfinite(moment).all(),
                "invalid Adam moment",
            )
        c.require((state["exp_avg_sq"] >= 0).all(), "negative second moment")
    return len(active)


def history(out):
    raw = (out / "training.jsonl").read_bytes().splitlines(keepends=True)
    c.require(
        STEP <= len(raw) < STEP + 128 and all(x.endswith(b"\n") for x in raw),
        "invalid stopped history",
    )
    rows = [json.loads(x) for x in raw]
    c.require(
        all(r["tokens"] == replay.TOKENS[i] for i, r in enumerate(rows, 1)),
        "wrong position count",
    )
    observed = c.counted_hours(rows)
    saved = c.counted_hours(rows[:STEP])
    return dict(
        logged=len(rows),
        discarded_updates=len(rows) - STEP,
        discarded_positions=rows[-1]["tokens"] - rows[STEP - 1]["tokens"],
        discarded_update_hours=observed - saved,
        retained_update_hours=saved,
        completed_attempt_update_hours=c.counted_hours(rows[:QUALIFIED]),
        prefix=hashlib.sha256(b"".join(raw[:STEP])).hexdigest(),
        tail=hashlib.sha256(b"".join(raw[STEP:])).hexdigest(),
    )


def verify(private, pilot, arm):
    recipe = c.Recipe(**c.design(arm, STOP))
    rid = recipe.id
    root = shared(pilot)
    out = root / "results" / rid
    work = private / "ledger" / rid / "004"
    remote = root / "ledger" / rid / "004"
    m = read(work / "manifest.json")
    ticket = read(private / "locks" / c.VERSION / (TICKET + ".json"))
    closed = read(work / "closed.json")
    spec = read(work / "spec.json")
    c.require(
        ops.git("rev-parse", "HEAD") == PIN
        and m["commit"] == ticket["commit"] == PIN
        and digest(ticket) == m["iterative_review"] == TICKET
        and ticket["attempts"][rid] == "004"
        and ticket["recipes"][rid] == digest(asdict(recipe))
        and c.validate(spec) == rid
        and spec["config"] == asdict(recipe)
        and m["spec"] == sha(work / "spec.json")
        and (private / "results" / rid).resolve() == out == out.resolve()
        and (out / "status").read_text().strip() == "running"
        and not (work.parent / "005").exists()
        and not (remote / "exit").exists()
        and all(
            sha(remote / p) == sha(work / p)
            for p in ("spec.json", "config.json", "manifest.json")
        )
        and closed["status"] == "job_stopped"
        and closed["job_id"] == read(work / "receipt.json")["job_id"]
        and 0 < int(closed["running_time_ms"]) < spec["minutes"] * 60000,
        "unexpected allocation or boundary",
    )
    source = c.identity("research")
    meta = audit.receipt(out, STEP)
    cursor = read(out / "latest.json")
    run = audit.metadata(out)
    c.require(
        cursor == dict(file=f"step-{STEP:06d}.pt", step=STEP, sha256=meta["sha256"])
        and run["requested"] == STOP
        and meta["source"] == run["source"] == ticket["source"] == source
        and meta["release_sha256"]
        == run["release_sha256"]
        == m["release"]
        == ticket["release"]
        == sha(private / "release" / PIN / "files.sha256")
        and meta["recipe"] == run["recipe"] == recipe.fixed()
        and meta["config"] == run["config"] == asdict(preset(arm))
        and meta["world"] == run["world"] == 8
        and meta["seed"] == run["seed"] == 42
        and meta["inventory"] == config.INVENTORY
        and not meta.get("blocked")
        and digest(train.profile(out)) == ticket["profiles"][rid]
        and digest(read(out / "dev-8954.json")) == ticket["scores"][rid]
        and digest(read(out / "canonical-8834.json")) == ticket["canonical"][rid],
        "unverified checkpoint",
    )
    train.long_eval.references(out, 1)
    report = history(out)
    tensors = check_adam(out / cursor["file"], meta, recipe)
    return dict(
        arm=arm,
        step=STEP,
        positions=meta["tokens"],
        optimizer_tensors=tensors,
        billed_attempt_hours=int(closed["running_time_ms"]) * 8 / 3600000,
        evidence=digest([closed, cursor, report, m]),
        **report,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    for arm in c.ROSTER:
        print(
            json.dumps(
                verify(args.private.resolve(), args.pilot.resolve(), arm),
                sort_keys=True,
                allow_nan=False,
            ),
            flush=True,
        )

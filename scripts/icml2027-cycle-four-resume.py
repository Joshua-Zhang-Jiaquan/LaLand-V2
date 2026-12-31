"""Offline preparation for the four interrupted 65K workers.

Check the archived evidence and produce an in-memory ticket for the old
trainer. No scheduler API, changes to the live directories or dispatch here.
"""

import argparse
import json
from pathlib import Path
import runpy

from cycle_four import campaign as c, train
from cycle_four.operator import shared
from data import read, sha
from evaluation.long_context import digest
from ops import controller as ops

scripts = Path(__file__).resolve().parent
interruption = runpy.run_path(str(scripts / "icml2027-cycle-four-interruption.py"))
PIN = interruption["PIN"]
STEP, STOP = interruption["STEP"], interruption["STOP"]
EVIDENCE = {
    "F1": "dcd458f092511993517f5fa5740800e433360090457d775aa4f50b427919b9f9",
    "F2": "aa3d7c4ef3e24b6d3791344fb219b0255c9885d9650447147b12b6dd4fd3a927",
    "H1": "15cfdd81245abee80b4ea8da0173a32005585dfbb5f30acec88a8c4f359195f8",
    "H2": "9905de6efc8a34cf0363a71692bc2c90a162944318fafe0dff3ec16b175ed69a",
}


def retained(archive, arm):
    expected = read(archive / "verification.json")["audit"]
    cursor = read(archive / "latest.json")
    closed = read(archive / "closed.json")
    manifest = read(archive / "manifest.json")
    report = interruption["history"](archive)
    c.require(
        expected["evidence"]
        == EVIDENCE[arm]
        == digest([closed, cursor, report, manifest])
        and expected["arm"] == arm
        and expected["step"] == cursor["step"] == STEP
        and closed["status"] == "job_stopped"
        and manifest["commit"] == PIN
        and all(expected[k] == v for k, v in report.items()),
        "changed interrupted run",
    )
    return expected


def archived(private, pilot, arm):
    rid = c.design(arm)["id"]
    archive = private / "interruptions" / "iterative-v4-9728" / rid
    out = shared(pilot) / "results" / rid
    work = private / "ledger" / rid / "004"
    record = retained(archive, arm)
    c.require(
        archive.resolve() == archive and archive.stat().st_mode & 0o077 == 0,
        "private backup required",
    )
    inventory = read(archive / "verification.json")["files"]
    required = {
        "latest.json",
        "step-009728.pt",
        "step-009728.json",
        "dev-9728.json",
        "run.json",
        "status",
        "cost.jsonl",
        "training.jsonl",
        "restart-8954.json",
        "closed.json",
        "receipt.json",
        "request.json",
        "manifest.json",
        "config.json",
        "spec.json",
        "gpu.csv",
        "worker.log",
    }
    c.require(set(inventory) == required, "incomplete backup")
    for name, checksum in inventory.items():
        source = out / name
        if name in ("worker.log", "gpu.csv"):
            source = shared(pilot) / "ledger" / rid / "004" / name
        elif name in (
            "closed.json",
            "receipt.json",
            "request.json",
            "manifest.json",
            "config.json",
            "spec.json",
        ):
            source = work / name
        saved = archive / name
        c.require(
            source.resolve() == source
            and saved.resolve() == saved
            and sha(source) == checksum == sha(saved),
            "interrupted evidence changed",
        )
    c.require(
        interruption["verify"](private, pilot, arm) == record,
        "interruption no longer matches",
    )
    return record


def prepare(private, pilot, minutes):
    c.require(
        ops.git("rev-parse", "HEAD") == PIN
        and not ops.git("status", "--porcelain", "--untracked-files=no"),
        "worker source changed",
    )
    c.require(type(minutes) is int and 15 <= minutes <= 720, "unsupported reservation")
    ticket = read(private / "locks" / c.VERSION / (interruption["TICKET"] + ".json"))
    c.require(
        digest(ticket) == interruption["TICKET"]
        and ticket["commit"] == PIN
        and ticket["source"] == c.identity("research"),
        "changed wave",
    )
    configs = {}
    ticket["recovery"] = {}
    for arm in c.ROSTER:
        cfg = c.design(arm, STOP)
        recipe = c.Recipe(**cfg)
        rid = recipe.id
        out = shared(pilot) / "results" / rid
        info = archived(private, pilot, arm)
        c.require(
            ticket["recipes"][rid] == digest(cfg)
            and ticket["attempts"][rid] == "004"
            and not (out / "pause").exists(),
            "wrong predecessor or hold",
        )
        ticket["cursors"][rid] = digest(read(out / "latest.json"))
        ticket["recovery"][rid] = info["evidence"]
        ticket["attempts"][rid] = "005"
        ticket["minutes"][rid] = minutes
        train.preflight(recipe, out.parent, ticket)
        configs[rid] = cfg
    return dict(ticket=ticket, configs=configs, review=digest(ticket))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--minutes", type=int, required=True)
    args = p.parse_args()
    batch = prepare(args.private.resolve(), args.pilot.resolve(), args.minutes)
    print(
        json.dumps(
            dict(
                event="offline_preflight",
                review=batch["review"],
                arms=c.ROSTER,
                step=STEP,
                stop=STOP,
                dispatched=False,
            )
        )
    )

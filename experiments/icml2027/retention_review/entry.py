"""Rehearse the read-only portion of worker startup against 17 published snapshots."""

from argparse import ArgumentParser
from pathlib import Path
import json
import sys

from data import check
from finalist_dev import records
from phase_c_intake import evidence, prelude as start
from training import config
from .balance import REPORTS, REHEARSAL, verified


def check_arm(private, pilot, name, signed, launcher):
    report = verified(REPORTS.parent / "screens" / (name + ".json"), signed["report"])
    receipt = report["receipt"]
    check(
        report["checkpoint"] == signed["checkpoint"]
        and report["step"] == 512
        and report["seed"] == 42
        and report["split"] == "development"
        and report["status"] == "complete"
        and receipt["id"] == name,
        "development receipt mismatch",
    )
    folder = private / "results" / name
    work = private / "ledger" / name / "001"
    spec = verified(start.file(work / "spec.json"), receipt["spec"])
    manifest = start.read(work / "manifest.json")
    meta = start.read(folder / "step-000512.json", signed["receipt"])
    check(
        spec["id"] == name
        and meta["sha256"] == signed["checkpoint"]
        and meta["step"] == 512
        and meta["tokens"] == 268435456
        and all(manifest[k] == receipt[k] for k in ("spec", "release", "commit")),
        "different training lineage",
    )
    # The two log hashes below are observations, not independent approval pins.
    training = folder / "training.jsonl"
    costs = folder / "cost.jsonl"
    train_hash, cost_hash = start.sha(training), start.sha(costs)
    trace = records.timeline(
        training.read_bytes(),
        costs.read_bytes(),
        expected_training=train_hash,
        expected_costs=cost_hash,
    )
    check(
        len(trace["hours"]) == 512
        and trace["hours"][-1] == meta["hours"]
        and "512" in trace["exits"]
        and 512 in trace["published"],
        "unexpected training timeline",
    )
    assets = dict(
        launcher=launcher,
        commit=receipt["commit"],
        release=receipt["release"],
        step=512,
        retained={"512": signed["receipt"]},
        training_sha256=train_hash,
        costs_sha256=cost_hash,
    )
    start.worker(private, assets)
    start.inputs(private, pilot, assets, manifest, spec)
    start.restore(folder, pilot, assets)
    return dict(
        checkpoint=signed["checkpoint"],
        receipt=signed["receipt"],
        execution=meta["replays"]["0"]["execution_sha256"],
        observed_history=start.digest([train_hash, cost_hash]),
        release=receipt["release"],
        teacher=bool(spec.get("teacher")),
    )


def check_all(private, pilot):
    items = verified(REPORTS / "optimizer-17.json", REHEARSAL)["checked"]
    check(len(items) == 17, "unexpected historical coverage")
    for path in (private, pilot):
        check(path.resolve() == path and path.is_dir(), "expected absolute input directory")
    launcher = evidence.launcher(config.releases(pilot))
    reviewed = {}
    for name, signed in sorted(items.items()):
        reviewed[name] = check_arm(private, pilot, name, signed, launcher)
        print("checked", len(reviewed), len(items), file=sys.stderr, flush=True)
    return dict(
        stage="screen",
        split="development",
        step=512,
        count=len(reviewed),
        prelude=launcher["source"],
        input_releases=len(launcher["packages"]),
        implementation=start.sha(Path(__file__).resolve()),
        historical=REHEARSAL,
        checked=reviewed,
        authorized=False,
        launched=False,
    )


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("--pilot", type=Path, required=True)
    a = cli.parse_args()
    print(json.dumps(check_all(a.private, a.pilot), allow_nan=False, indent=2, sort_keys=True))

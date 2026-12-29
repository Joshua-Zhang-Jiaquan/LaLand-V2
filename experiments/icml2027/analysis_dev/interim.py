"""Read only the pinned 128-step prefix of two development screens.

These paired diagnostics never make selections. They are independent of
the final 512-step and matched-hour reports.
"""

import argparse
import json
import math
from pathlib import Path

from campaign.anchor import compare as decide
from campaign.matrix import ANCHORS, catalog, experiment
from ops.controller import digest, read, require, save
from ops.report import history, rollup, steady
from training.config import Recipe, INVENTORY, LONG_DEV
from training.qualification import summarize
from .screens import (
    SUBJECT, TRAINERS, compare, expected_annotation, schedules, screen_origin,
)

STEP = 128


def timed_events(path):
    events = []
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            events.append(row)
            if row["step"] == STEP and row["event"] == "update":
                break
    require(events[-1]["step"] == STEP and events[-1]["event"] == "update", "no timed endpoint")
    require({x["step"] for x in events if x["event"] == "restored"} == {1, 2}, "replay missing")
    return events


def verify(private, label, arch):
    spec = experiment(label, arch, SUBJECT)
    cfg = Recipe(**spec["config"])
    identity = cfg.id
    root = private / "results" / identity
    ledger = private / "ledger" / identity / "001"
    packet = read(ledger / "manifest.json")
    origin, release = screen_origin(label, arch)
    meta = read(root / "step-000128.json")
    require(
        packet["name"] == identity + "/001"
        and packet["phase"] == "screen"
        and packet["commit"] == origin
        and packet["release"] == meta["release_sha256"] == release
        and digest(private / "release" / origin / "files.sha256") == release
        and packet["spec"] == digest(ledger / "spec.json")
        and read(ledger / "spec.json") == spec
        and meta["source"] == TRAINERS[cfg.model]
        and meta["recipe"] == cfg.fixed()
        and meta["inventory"] == INVENTORY
        and meta["long_dev"] == LONG_DEV
        and meta["annotations"] == expected_annotation(arch)
        and meta["seed"] == 42 and STEP in meta["pins"]
        and meta["tokens"] == 67108864,
        "unregistered screen prefix",
    )
    roll = rollup(root, STEP)
    rows = history(root, STEP)
    dev = read(root / "dev-128.json")
    require(
        dev["split"] == "development" and dev["retrieve"] and dev["span"] == 16384
        and dev["hours"] == rows[-1]["hours"] == meta["hours"]
        and rows[-1]["dev_metric"] == "causal" and rows[-1]["dev"] == dev["causal"]
        and roll["intervals"][-1]["last"] == STEP,
        "wrong development checkpoint",
    )
    events = timed_events(root / "cost.jsonl")
    prof = summarize(rows[:120], 0)
    replay = read(root / "replay-16384.json")
    require(
        prof == read(root / "profile-16384.json")
        and prof["first"] == 21 and prof["last"] == 120
        and replay == meta["replays"]["0"]
        and replay["execution_sha256"] == digest(root / "execution-16384.json")
        and len(replay["checks"]) == 8
        and all(r["values"] > 0 and math.isfinite(r["max_abs"]) for r in replay["checks"]),
        "inconsistent qualification",
    )
    aggregate = roll["intervals"][-1]["development"]
    record = dict(
        id=identity, release=release, checkpoint=roll["checkpoint"], hours=meta["hours"],
        development=digest(root / "dev-128.json"),
        long_nll=aggregate["causal"], short_nll=aggregate["metrics"]["short"]["nll"],
        domains={k: v["long"]["nll"] for k, v in aggregate["domains"].items()},
        linked_correct=round(aggregate["linked"]["overall"]["learned"]["exact"] * 512),
        net={k: aggregate["domains"][k]["net"] for k in ("english", "chinese")},
        training_rate=prof["training_throughput"],
        telemetry=steady(private, identity, events, prof),
        max_abs=max(r["max_abs"] for r in replay["checks"]),
    )
    return dev, record, (meta["data"], meta["screen"])


def build(private, first, second):
    folder = private / "screen"
    decision = decide({k: read(folder / "reports" / f"s{k}-s42.json") for k in ANCHORS})
    anchor = decision["anchor"]
    require(decision == read(folder / "anchor.json"), "unverified selection")
    require((first, second) in schedules(anchor), "unregistered contrast")
    entries = {int(k[:2]): (k, v) for k, v in catalog(anchor).items()}
    a, ra, ca = verify(private, *entries[first])
    b, rb, cb = verify(private, *entries[second])
    require(ca == cb, "different training streams")
    delta = compare(a, b)
    return dict(
        split="development", exploratory=True, step=STEP, positions=67108864, seed=42,
        unit="paired documents", draws=10000,
        first=ra, second=rb, first_minus_second=delta,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("slots", nargs=2, type=int)
    args = cli.parse_args()
    save(args.out, build(args.private, *args.slots), exclusive=True)

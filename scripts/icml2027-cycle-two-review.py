"""Read-only review of completed development workers. Output contains aggregates only."""

import argparse
import json
import math
from pathlib import Path

from data import read, sha
from evaluate import DOMAINS
from evaluation.long_context import digest, is_hash
from cycle_two.campaign import VERSION, Recipe, design, endpoint, identity, require
from iterative.review import bill
from cycle_two import layout
import runpy
from training import audit


qualification = runpy.run_path(str(Path(__file__).with_name("icml2027-iterative-review.py")))[
    "qualification"
]


def restart(out, step):
    report = read(out / f"restart-{step}.json")
    record = read(out / f"step-{step:06d}.json")
    require(
        report["world"] == 8
        and report["bucket_cap_mb"] == 64
        and report["checkpoint"]
        == dict(file=f"step-{step:06d}.pt", step=step, sha256=record["sha256"])
        and report["discarded_positions"] == report["credited_positions"] == 1048576
        and [r["step"] for r in report["updates"]] == [step + 1, step + 2]
        and all(len(r["checks"]) == 8 for r in report["updates"]),
        "restart evidence",
    )
    checks = [c for r in report["updates"] for c in r["checks"]]
    return dict(
        exact=sum(c["exact"] for c in checks),
        total=len(checks),
        max_abs=max(c["max_abs"] for c in checks),
        max_metric_difference=max(max(c["loss_differences"].values()) for c in checks),
    )


def allocation_verified(work, closed):
    return (
        closed["status"] == "job_succeeded"
        and (work / "exit").read_text().split()[0] == "0"
    )


def charge(private, recipe, commit):
    ledger = private / "ledger" / recipe.id
    attempts = sorted(ledger.glob("*/request.json"))
    require(attempts, "missing allocations")
    elapsed = 0
    for i, path in enumerate(attempts, 1):
        work = path.parent
        manifest = read(work / "manifest.json")
        closed = read(work / "closed.json")
        spec = read(work / "spec.json")
        cfg = read(work / "config.json")
        pin = manifest["iterative_review"]
        require(is_hash(pin), "invalid review digest")
        ticket = read(private / "locks" / VERSION / (pin + ".json"))
        require(
            digest(ticket) == pin
            and ticket["commit"] == commit
            and ticket["release"]
            == manifest["release"]
            == sha(private / "release" / commit / "files.sha256")
            and ticket["attempts"][recipe.id] == work.name
            and ticket["recipes"][recipe.id] == digest(cfg)
            and ticket["minutes"][recipe.id] == spec["minutes"]
            and work.name == f"{i:03d}"
            and manifest["commit"] == commit
            and manifest["spec"] == sha(work / "spec.json")
            and spec["config"] == cfg
            and Recipe(**cfg).fixed() == recipe.fixed()
            and closed["job_id"] == read(work / "receipt.json")["job_id"]
            and allocation_verified(work, closed)
            and int(closed["running_time_ms"]) > 0,
            "unreconciled allocation",
        )
        elapsed += int(closed["running_time_ms"])
    require(cfg["steps"] == recipe.steps, "wrong final request")
    return elapsed * 8 / 3600000


def review(private, pilot, commit, steps, arms):
    pin = layout.commitment(pilot)
    require(is_hash(commit), "invalid release commit")
    models = {}
    reference = None
    for arm in arms:
        recipe = Recipe(**design(arm, steps))
        out = private / "results" / recipe.id
        run = audit.metadata(out)
        record = read(out / f"step-{steps:06d}.json")
        require(
            (out / "status").read_text().strip() == "complete"
            and read(out / "latest.json")
            == dict(file=f"step-{steps:06d}.pt", sha256=record["sha256"], step=steps)
            and run["requested"] == steps
            and run["recipe"] == recipe.fixed()
            and run["source"] == identity("research")
            and run["release_sha256"] == sha(private / "release" / commit / "files.sha256")
            and all(
                run[k] == record[k]
                for k in (
                    "release_sha256",
                    "seed",
                    "world",
                    "source",
                    "config",
                    "long_dev",
                    "screen",
                    "inventory",
                )
            )
            and record["replays"]["0"] == read(out / "replay-16384.json"),
            "unverified training state",
        )
        hours = charge(private, recipe, commit)
        dev = endpoint(out, recipe, pin)
        require(0 < dev["hours"] <= hours and 0 < dev["causal"] < math.inf, "invalid cost or loss")
        if reference is None:
            reference = dev
            inputs = record["data"]
        layout.paired(reference, dev)
        require(record["data"] == inputs, "unpaired runs")
        linked = dev["linked"]["overall"]
        models[arm] = dict(
            **qualification(out, steps),
            restarts={str(i): restart(out, i) for i in (120, 512) if steps > i},
            retrieval=layout.summary(dev),
            parameters=run["params"],
            teacher_parameters=run["teacher_params"],
            trainer_hours=dev["hours"],
            scientific_hours=bill(recipe, private, dev["hours"]),
            scheduler_hours=hours,
            short=dev["metrics"]["short"]["nll"],
            full=dev["causal"],
            linked_queries=linked["queries"],
            linked_exact=round(linked["queries"] * linked["learned"]["exact"]),
            by_language={
                d: {k: dev["domains"][d][k] for k in ("region_hit", "exact", "removed", "net")}
                for d in DOMAINS[:2]
            },
        )
    require(len(models) == len(arms) > 0, "empty or duplicate arms")
    return dict(
        source=identity("research"),
        commit=commit,
        steps=steps,
        seed=42,
        split="development",
        width=16384,
        positions=524288 * steps,
        models=models,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("arms", nargs="+")
    a = parser.parse_args()
    print(
        json.dumps(
            review(a.private, a.pilot, a.commit, a.steps, a.arms),
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
    )

"""Read-only review of completed development workers. Output contains aggregates only."""

import argparse
import json
import math
from pathlib import Path

from data import read, sha
from evaluate import DOMAINS
from evaluation import development
from evaluation.long_context import digest, is_hash
from iterative.campaign import Recipe, design, endpoint, identity, require
from iterative.review import bill
from phase_c_handoff.contract import cases
from training import audit


def qualification(out, steps):
    profile = audit.profiles([out], 16384)["profiles"][0]
    replay = read(out / "replay-16384.json")
    traces = read(out / "execution-16384.json")["workers"]
    require(
        sorted(t["rank"] for t in traces) == list(range(8))
        and profile["warmup"] == 20
        and profile["measured"] == 100
        and profile["cost"]["sample_step"] == replay["step"] == 2,
        "incomplete hardware evidence",
    )
    mass = [t["mass_audit"] for t in traces]
    require(
        all(
            m and m["coordinates"] > 0 and m["nonpositive"] == m["nonfinite"] == m["flagged"] == 0
            for m in mass
        ),
        "inspect corrected memory",
    )
    with (out / "training.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    require(
        len(rows) == steps
        and all(
            row["step"] == i
            and row["tokens"] == i * 524288
            and row["width"] == 16384
            and row["batch"] == 32
            and row["packed"] == [12, 1024, 65]
            and 0 < row["grad"] < math.inf
            and math.isfinite(row["objective"])
            and 0 < row["peak_board_fraction"] < 0.99
            for i, row in enumerate(rows, 1)
        ),
        "invalid training trace",
    )
    return dict(
        replay_max_abs=max(r["max_abs"] for r in replay["checks"]),
        replay_max_metric_difference=max(
            max(r["loss_differences"].values()) for r in replay["checks"]
        ),
        positive_coordinates=sum(m["coordinates"] for m in mass),
        max_grad_norm=max(row["grad"] for row in rows),
        positions_per_second=profile["training_throughput"],
        peak_board_gib=profile["peak_board_gib"],
        matrix_flops_per_position=profile["cost"]["matrix_flops_per_position"],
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
        ticket = read(private / "locks" / "iterative-v1" / (pin + ".json"))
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
            and closed["status"] == "job_succeeded"
            and int(closed["running_time_ms"]) > 0
            and (work / "exit").read_text().split()[0] == "0",
            "unreconciled allocation",
        )
        elapsed += int(closed["running_time_ms"])
    require(cfg["steps"] == recipe.steps, "wrong final request")
    return elapsed * 8 / 3600000


def review(private, commit, steps, arms):
    require(is_hash(commit), "invalid release commit")
    models = {}
    reference = None
    for arm in arms:
        base, sep, repair = arm.partition("-")
        require(not sep or repair, "missing repair")
        recipe = Recipe(**design(base, steps, repair or None))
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
        dev = endpoint(out, recipe)
        require(0 < dev["hours"] <= hours and 0 < dev["causal"] < math.inf, "invalid cost or loss")
        if reference is None:
            reference = dev
            inputs = record["data"]
        development._paired(reference, dev)
        require(cases(reference) == cases(dev) and record["data"] == inputs, "unpaired runs")
        linked = dev["linked"]["overall"]
        models[arm] = dict(
            **qualification(out, steps),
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
    parser.add_argument("--commit", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("arms", nargs="+")
    a = parser.parse_args()
    print(
        json.dumps(
            review(a.private, a.commit, a.steps, a.arms), allow_nan=False, indent=2, sort_keys=True
        )
    )

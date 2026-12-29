"""Verify checkpoints and build public numerical aggregates from a private run."""

import argparse
import csv
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

from .controller import digest, read, require, save

DOMAINS = ("english", "chinese", "math", "qa")


def telemetry(path, tail=None):
    """Time samples are reported separately from the high-water memory mark."""
    rows = []
    with path.open() as f:
        for group in csv.reader(f, skipinitialspace=True):
            if len(group) != 6:
                continue
            try:
                _, i, u, used, total, w = group
                row = (int(i), float(u), float(used) / 1024, float(used) / float(total), float(w))
            except (ValueError, ZeroDivisionError):
                continue
            require(
                0 <= row[0] < 8 and 0 <= row[1] <= 100 and 0 <= row[3] <= 1 and 0 <= row[4] < 2000,
                "bad telemetry",
            )
            rows.append(row)
    by_gpu = [[r for r in rows if r[0] == i] for i in range(8)]
    n = min(map(len, by_gpu))
    if tail:
        n = min(n, tail)
    require(n > 0, "incomplete telemetry")
    av = [
        [statistics.fmean(x[j] for x in readings[-n:]) for j in range(1, 5)] for readings in by_gpu
    ]
    return dict(
        samples_per_gpu=n,
        mean_util_pct=statistics.fmean(r[0] for r in av),
        min_gpu_mean_util_pct=min(r[0] for r in av),
        mean_board_gib=statistics.fmean(r[1] for r in av),
        mean_memory_fraction=statistics.fmean(r[2] for r in av),
        min_gpu_mean_memory_fraction=min(r[2] for r in av),
        mean_power_w=statistics.fmean(r[3] for r in av),
    )


def history(run, step):
    """Include the exact committed prefix of a possibly active trainer."""
    from data import schedule

    rows = []
    positions = 0
    with (run / "training.jsonl").open() as f:
        for i, (_, n, b) in enumerate(schedule(), 1):
            j = json.loads(next(f))
            positions += n * b
            require(
                i == j["step"] and positions == j["tokens"] and n == j["width"], "cursor mismatch"
            )
            for k in (
                "seconds",
                "throughput",
                "grad",
                "denoise",
                "answers",
                "router",
                "background",
                "lr",
                "board_gib",
                "reserved_gib",
            ):
                require(math.isfinite(j[k]) and j[k] >= 0, "invalid metric")
            require(
                math.isclose(j["seconds"] * j["throughput"], n * b, rel_tol=1e-4),
                "throughput inconsistency",
            )
            rows.append(j)
            if i == step:
                break
    require(len(rows) == step, "incomplete log")
    return rows


def development(report):
    from evaluate import aggregate

    require(set(report["domains"]) == set(DOMAINS), "domain inventory")
    require(
        Counter(x["domain"] for x in report["rows"]) == {d: 64 for d in DOMAINS}, "domain counts"
    )
    require(all(0 <= x["id"] < 64 for x in report["rows"]), "invalid document")
    recalculated = aggregate([report])
    for k in ("domains", "denoise", "first"):
        require(report[k] == recalculated[k], "aggregate mismatch")
    return dict(
        masked_ce=report["denoise"], block_start_nll=report["first"], domains=report["domains"]
    )


def rollup(run, step):
    from data import schedule

    ck = run / f"step-{step:06d}.pt"
    meta = read(ck.with_suffix(".json"))
    require(
        digest(ck) == meta["sha256"] and meta["step"] == step and meta["world"] == 8, "checkpoint"
    )
    require(meta["tokens"] == sum(n * b for _, n, b in list(schedule())[:step]), "wrong positions")
    rows = history(run, step)
    split = []
    start = 0
    for j in rows:
        i = j["step"]
        if "dev" not in j and i != step:
            continue
        interval = rows[start:i]
        means = {
            k: statistics.fmean(z[k] for z in interval)
            for k in ("denoise", "answers", "router", "background", "grad")
        }
        section = dict(
            first=start + 1,
            last=i,
            positions=j["tokens"],
            training_means=means,
            median_rate=statistics.median(z["throughput"] for z in interval),
            peak_board_gib=max(z["board_gib"] for z in interval),
            train_seconds=sum(z["seconds"] for z in interval),
        )
        path = run / f"dev-{i}.json"
        if "dev" in j:
            report = read(path)
            require(report["denoise"] == j["dev"], "changed dev")
            section["development"] = development(report)
        split.append(section)
        start = i
    return dict(
        step=step,
        positions=meta["tokens"],
        seed=meta["seed"],
        source=meta["source"],
        checkpoint=meta["sha256"],
        world=8,
        intervals=split,
    )


def pilot(root, arm, step):
    from evaluation.diagnose import receipt

    run = root / "run" / arm
    _, meta, h = receipt(run / f"step-{step:06d}.pt", root)
    require(meta["arm"] == arm, "pilot arm")
    report = rollup(run, step)
    require(h == report["checkpoint"], "checkpoint changed during analysis")
    report.update(arm=arm, split="development", model="legacy", params=199635840)
    return report


def attempt(private, name):
    require(re.fullmatch("[a-z0-9][a-z0-9-]{1,36}", name), "run name")
    paths = sorted((private / "ledger" / name).glob("*/request.json"))
    require(paths, "untracked job")
    bill = 0.0
    for p in paths:
        d = p.parent
        closed = read(d / "closed.json")
        require(closed["job_id"] == read(d / "receipt.json")["job_id"], "wrong receipt")
        require(closed["running_time_ms"] is not None, "no cost")
        bill += int(closed["running_time_ms"]) * 8 / 3600000
    require(
        closed["status"] == "job_succeeded" and (d / "exit").read_text().split()[0] == "0",
        "unfinished job",
    )
    manifest = read(d / "manifest.json")
    require(
        manifest["spec"] == digest(d / "spec.json") and manifest["name"] == name + "/" + d.name,
        "changed recipe",
    )
    require(
        manifest["release"] == digest(private / "release" / manifest["commit"] / "files.sha256"),
        "changed source",
    )
    spec = read(d / "spec.json")
    require(spec["id"] == name, "wrong id")
    meta = dict(
        id=name,
        commit=manifest["commit"],
        release=manifest["release"],
        spec=manifest["spec"],
        scheduler_gpu_hours=bill,
        attempts=len(paths),
        telemetry=telemetry(d / "gpu.csv"),
    )
    return private / "results" / name, spec, meta


def diagnostic(private, root, name):
    from evaluation.statistics_dev import summarize
    from evaluation.diagnose import receipt

    run, spec, meta = attempt(private, name)
    require(spec["kind"] == "diagnose", "not a pilot diagnostic")
    _, identity, h = receipt(private / "pins" / spec["checkpoint"], root)
    complete = read(run / "complete.json")
    require(
        complete["files"] == {k: digest(run / k) for k in ("trials.json", "diagnostic.json")},
        "changed results",
    )
    result = read(run / "diagnostic.json")
    require(
        result["checkpoint"] == complete["checkpoint"] and result["checkpoint"]["sha256"] == h,
        "wrong checkpoint",
    )
    require(
        result["split"] == complete["split"] == "development" and result["world"] == 8,
        "wrong split",
    )
    trials = read(run / "trials.json")
    recomputed = summarize(trials, 2)
    for k, v in recomputed.items():
        require(v == result[k], "failed to reproduce " + k)
    ref = read(root / "run" / identity["arm"] / f"dev-{identity['step']}.json")["trials"]
    match = None
    if ref:
        prior = {(x["domain"], x["id"]): x for x in ref}
        require(len(prior) == 40, "wrong reference")
        changes = Counter()
        delta = []
        for row in trials:
            if row["repeat"] != 0:
                continue
            prev = prior.pop((row["domain"], row["id"]))
            case = row["cases"]["intact"]
            for k, v in (
                ("hit", case["hit"]),
                ("region_hit", case["region_hit"]),
                ("first", case["results"]["learned"]["first"]),
            ):
                changes[k] += int(v != prev[k])
            for k, cond in [
                ("exact", "intact"),
                ("removed", "removed"),
                ("latest", "updated"),
                ("unrelated", "unrelated"),
            ]:
                changes[k] += int(row["cases"][cond]["results"]["learned"]["exact"] != prev[k])
            delta.append(abs(prev["nll"] - case["results"]["learned"]["first_nll"]))
        require(not prior, "missing prior comparison")
        match = dict(
            documents=len(delta), changed=dict(changes), max_abs_first_nll_change=max(delta)
        )
    # Reconstruct the public payload from aggregates. Keep filenames, labels,
    # prompts, predictions and the digest of private trials in private storage.
    for k in (
        "phase",
        "split",
        "span",
        "panel",
        "tokenizer",
        "world",
        "precision",
        "torch",
        "cuda",
        "peak_reserved_gib",
        "worker_seconds",
    ):
        recomputed[k] = result[k]
    meta.update(
        historical_replay=match,
        checkpoint=h,
        arm=identity["arm"],
        step=identity["step"],
        evaluator=result["checkpoint"]["evaluator"],
    )
    return dict(receipt=meta, measurements=recomputed)


def objective(private, name):
    run, spec, record = attempt(private, name)
    require(spec["kind"] == "train" and spec["config"]["model"] == "legacy_b", "wrong worker")
    last = read(run / "latest.json")
    require(
        (run / "status").read_text().strip() == "complete"
        and last["step"] == spec["config"]["steps"],
        "partial",
    )
    events = [json.loads(x) for x in (run / "cost.jsonl").read_text().splitlines()]
    require({e["step"] for e in events if e["event"] == "restored"} == {1, 2}, "replay missing")
    require(events[-1]["event"] == "exit", "no cost terminator")
    report = rollup(run, last["step"])
    require(report["checkpoint"] == last["sha256"], "commit pointer")
    prof = read(run / "profile.json")
    require(prof["warmup"] == 20 and prof["measured"] == 100, "profile")
    report.update(
        split="development", profile=prof, receipt=record, trainer_gpu_hours=events[-1]["hours"]
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--step", type=int)
    args = parser.parse_args()
    if args.run in ("A", "B"):
        result = pilot(args.pilot, args.run, args.step)
    elif args.run.startswith("diag-"):
        result = diagnostic(args.private, args.pilot, args.run)
    else:
        result = objective(args.private, args.run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, result, exclusive=True)


if __name__ == "__main__":
    main()

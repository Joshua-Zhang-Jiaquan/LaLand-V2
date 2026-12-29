"""Verify checkpoints and build public numerical aggregates from a private run."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

from .controller import digest, read, require, save

DOMAINS = ("english", "chinese", "math", "qa")


def telemetry(path, tail=None, interval=None):
    """Time samples are reported separately from the high-water memory mark."""
    rows = []
    with path.open() as f:
        for group in csv.reader(f, skipinitialspace=True):
            if len(group) != 6:
                continue
            try:
                stamp, i, u, used, total, w = group
                if interval:
                    epoch = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f")
                    epoch = epoch.replace(tzinfo=timezone.utc).timestamp()
                    if not interval[0] < epoch <= interval[1]:
                        continue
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


def steady(private, name, events, profile):
    """Use the UTC sampler on all eight boards during timed updates only."""
    attempts = sorted((private / "ledger" / name).glob("*/gpu.csv"))
    start, end = profile["first"] - 1, profile["last"]
    ticks = [e for e in events if e["event"] == "update" and start <= e["step"] <= end]
    require([e["step"] for e in ticks] == list(range(start, end + 1)), "profile clock")
    require(len({e["attempt"] for e in ticks}) == 1, "profile interrupted")
    lo, hi = ticks[0]["epoch"], ticks[-1]["epoch"]
    require(0 < lo < hi, "clock reversed")
    for path in attempts:
        try:
            result = telemetry(path, interval=(lo, hi))
        except ValueError as exc:
            if str(exc) == "incomplete telemetry":
                continue
            raise
        require(result["samples_per_gpu"] >= (hi - lo) / 4, "sparse sampling")
        return dict(result, first=start + 1, last=end, seconds=hi - lo)
    raise ValueError("missing timed telemetry")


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


def causal_development(report, family):
    """Recompute all same-panel statistics after resharding. Return aggregates only."""
    from evaluation import controls, development as dev, linked

    control = family == "controls"
    api = controls if control else dev
    payloads = ("rows", "trials", "constructed")
    parts = [dict(report, rank=i, **{k: report[k][i::8] for k in payloads}) for i in range(8)]
    fresh = api.aggregate(parts)
    extras = {"hours", "promotion", "linked"}
    require(fresh == {k: v for k, v in report.items() if k not in extras}, "causal aggregate")
    for key in payloads:
        fresh.pop(key)
    if "promotion" in report:
        require(type(report["promotion"]) is bool, "gate type")
        fresh["promotion"] = report["promotion"]
    if fresh["retrieve"]:
        link = report["linked"]
        parts = [dict(link, rank=i, records=link["records"][i::8]) for i in range(8)]
        checked = (controls if control else linked).linked_aggregate(parts)
        require(checked == link and not checked["oracle"], "training linked aggregate")
        checked.pop("records")
        fresh["linked"] = checked
    else:
        require("linked" not in report, "unexpected retrieval panel")
    return fresh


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
            key = j.get("dev_metric", "denoise")
            require(key in ("denoise", "causal") and report[key] == j["dev"], "changed dev")
            if key == "causal":
                section["development"] = causal_development(report, meta["recipe"]["model"])
            else:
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
    record["timed"] = steady(private, name, events, prof)
    report.update(
        split="development", profile=prof, receipt=record, trainer_gpu_hours=events[-1]["hours"]
    )
    return report


def research(private, name):
    """Reconcile one completed or development-held research or control worker."""
    from training.config import Recipe, STARTS, STEPS
    from training.execution import rates
    from training.qualification import summarize

    run, spec, receipt = attempt(private, name)
    cfg = Recipe(**spec["config"])
    require(cfg.model in ("research", "controls") and cfg.id == name, "job family")
    step = read(run / "latest.json")["step"]
    side = read(run / f"step-{step:06d}.json")
    identity = read(run / "run.json")
    status = (run / "status").read_text().strip()
    held = status == "held at development gate"
    require(
        (held and read(run / "blocked.json")["step"] == side["blocked"] == step)
        or (status == "complete" and step == cfg.steps),
        "unfinished training",
    )
    require(
        identity["recipe"] == side["recipe"] == cfg.fixed()
        and identity["release_sha256"] == side["release_sha256"] == receipt["release"]
        and all(
            side[k] == v
            for k, v in identity.items()
            if k not in ("requested", "params", "trainable", "teacher_params")
        ),
        "source or recipe mismatch",
    )
    events = [json.loads(x) for x in (run / "cost.jsonl").read_text().splitlines()]
    require(events[-1]["event"] == "exit", "no cost terminator")
    roll = rollup(run, step)
    require(roll["checkpoint"] == read(run / "latest.json")["sha256"], "commit pointer")
    rows = history(run, step)
    profiles = []
    for stage, start in enumerate(STARTS):
        if step < start:
            break
        n = STEPS[start - 1][1]
        require(step >= start + 119, "partial profile")
        replay = read(run / f"replay-{n}.json")
        measured = run / f"execution-{n}.json"
        require(
            replay == side["replays"][str(stage)]
            and replay["execution_sha256"] == digest(measured)
            and replay["step"] == start + 1
            and len(replay["checks"]) == 8
            and all(x["values"] > 0 and math.isfinite(x["max_abs"]) for x in replay["checks"]),
            "replay record mismatch",
        )
        restored = {e["step"] for e in events if e["event"] == "restored"}
        require({start, start + 1} <= restored, "restore missing")
        prof = summarize(rows[start - 1 : start + 119], stage)
        require(prof == read(run / f"profile-{n}.json"), "profile changed")
        execution = read(measured)
        cost = rates(execution, prof)
        mass = [w.get("mass_audit") for w in execution["workers"]]
        if cfg.model == "research" and cfg.architecture.get("correction", "surviving") in (
            "subtract",
            "surviving",
        ):
            require(all(mass), "no subtraction measurement")
        if any(mass):
            require(
                len(mass) == 8
                and all(x and x["coordinates"] > 0 and x["eps_multiple"] == 16 for x in mass),
                "incomplete mass sample",
            )
            cost["mass_audit"] = {
                k: sum(x[k] for x in mass)
                for k in ("coordinates", "nonfinite", "nonpositive", "flagged")
            }
        require(
            rates(execution, prof) == read(run / f"cost-profile-{n}.json") and cost["world"] == 8,
            "execution changed",
        )
        profiles.append(
            dict(
                profile=prof,
                replay=replay,
                cost=cost,
                telemetry=steady(private, name, events, prof),
            )
        )
    roll.update(
        split="development",
        receipt=receipt,
        trainer_gpu_hours=events[-1]["hours"],
        profiles=profiles,
        status=status,
        recipe=cfg.fixed(),
        params=identity["params"],
        trainable=identity["trainable"],
        teacher_params=identity["teacher_params"],
    )
    return roll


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
        specs = sorted((args.private / "ledger" / args.run).glob("*/spec.json"))
        require(specs, "unknown experiment")
        model = read(specs[-1])["config"]["model"]
        result = (objective if model == "legacy_b" else research)(args.private, args.run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, result, exclusive=True)


if __name__ == "__main__":
    main()

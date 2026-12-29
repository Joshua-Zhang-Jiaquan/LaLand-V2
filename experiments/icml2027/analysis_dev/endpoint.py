"""Independently reconstruct the 16K pilot gate, telemetry and paired language effects."""

import argparse
import csv
import statistics
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from data import read, check, save, sha
from evaluate import DOMAINS, gate
from ops.report import pilot, history, development, telemetry
from .scoring import collect, reproduce, effects
from .linked_delta import linked_effects


def check_boundary(folder, current, reference):
    for r in (current, reference):
        development(r)
        check(
            {(x["domain"], x["id"]) for x in r["trials"]}
            == {(d, i) for d in DOMAINS[:2] for i in range(20)}
            and len(r["trials"]) == 40,
            "incomplete gate cases",
        )
    reasons = []
    short = {}
    for d in DOMAINS:
        obs = current["domains"][d]
        short[d] = obs["short"][0] / reference["domains"][d]["short"][0] - 1
        if d not in DOMAINS[:2]:
            continue
        if obs["region_hit"] < 14:
            reasons.append(f"{d}_region")
        if obs["exact"] - obs["removed"] < 2:
            reasons.append(f"{d}_net")
        if short[d] > 0.02:
            reasons.append(f"{d}_short")
    check(bool(gate(current, reference)) == (not reasons), "different gate decisions")
    state = (folder.parent / "status").read_text().strip()
    check(reasons and state == "held at development gate", "expected a recorded hold")
    check(
        read(folder / "blocked.json") == {"reason": "development gate", "step": 8834},
        "wrong gate marker",
    )
    probes = {
        name: {
            field: current["domains"][name][field]
            for field in ("region_hit", "hit", "exact", "removed")
        }
        for name in DOMAINS[:2]
    }
    return dict(
        state=state,
        failure_reasons=reasons,
        short_masked_relative=short,
        per_language=20,
        probes=probes,
    )


def matched_training(x, y):
    def order(rows):
        return sorted(rows, key=lambda row: (DOMAINS.index(row["domain"]), row["id"]))

    a, b = order(x["rows"]), order(y["rows"])
    check(
        [(r["domain"], r["id"]) for r in a] == [(r["domain"], r["id"]) for r in b],
        "different text panel",
    )
    picks = np.random.default_rng(42).integers(64, size=(4, 10000, 64))
    out = {}
    for i, name in enumerate(("masked_ce", "block_start_nll", "first_accuracy")):
        diffs = np.array([r["long"][i] - t["long"][i] for r, t in zip(a, b, strict=True)]).reshape(
            4, 64
        )
        dist = diffs[np.arange(4)[:, None, None], picks].mean((0, 2))
        out[name] = dict(
            estimate=float(diffs.mean()),
            ci95=np.quantile(dist, [0.025, 0.975]).tolist(),
            domains=dict(zip(DOMAINS, diffs.mean(1).tolist(), strict=True)),
        )
    return out


def endpoint(private, root):
    run = root / "run/B"
    latest = read(run / "latest.json")
    check(latest == {"file": "step-008834.pt", "step": 8834}, "wrong boundary")
    record = pilot(root, "B", 8834)
    check(
        record["positions"] == 4631290880
        and sha(private / "pins/B/step-008834.pt") == record["checkpoint"],
        "position count or checkpoint changed",
    )
    current, reference = read(run / "dev-8834.json"), read(run / "ref-0.json")
    check(reference == read(run / "dev-128.json"), "gate reference")
    record["gate"] = check_boundary(run, current, reference)
    record["training_deltas"] = {
        f"final_minus_{step}": matched_training(current, read(run / f"dev-{step}.json"))
        for step in (128, 4736)
    }
    record["bootstrap"] = dict(draws=10000, seed=42, unit="document", strata=list(DOMAINS))
    gpu = root / "run/gpu.csv"
    with gpu.open() as f:
        stamps = [x[0] for x in csv.reader(f) if len(x) == 6]
    end = datetime.strptime(stamps[-1], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
    stats = telemetry(gpu, interval=(end.timestamp() - 1800, end.timestamp()))
    check(stats["samples_per_gpu"] >= 800, "missing board data")
    logs = history(run, 8834)
    rec = logs[-101:-1]
    check(
        rec[0]["step"] == 8734
        and rec[-1]["step"] == 8833
        and len(rec) == 100
        and all(v["width"] == 16384 for v in rec)
        and logs[-1]["width"] == 15936,
        "wrong last steps",
    )
    record["closing_window"] = dict(
        end_utc=end.isoformat(),
        last_1800_seconds=stats,
        packed_steps=[8734, 8833],
        median_positions_per_second=statistics.median(r["throughput"] for r in rec),
        adjustment_positions_per_second=logs[-1]["throughput"],
    )
    return record


def causal(private):
    earlier = collect(private, "score-pilot")
    latest = collect(private, "score-pilot-16k")
    bind = latest["measurements"][0]["checkpoint"]
    check(
        bind["arm"] == "B"
        and bind["step"] == 8834
        and bind["positions"] == 4631290880
        and len(latest["measurements"]) == 1,
        "boundary identity",
    )
    target = reproduce(private / "results/score-pilot-16k/000")[1]
    earlier_pairs = {}
    for i, record in enumerate(earlier["measurements"]):
        src = record["checkpoint"]
        check(src["evaluator"] == bind["evaluator"], "different scorer")
        prior = reproduce(private / "results/score-pilot" / f"{i:03d}")[1]
        ref = f'{src["arm"]}{src["step"]}'
        earlier_pairs[ref] = dict(
            reference=src["sha256"],
            delta=effects(target["language"], prior["language"]),
            linked_delta=linked_effects(target["linked"], prior["linked"]),
        )
    latest["linked_bootstrap"] = dict(
        draws=10000, seed=42, unit="document", strata=["domain", "task"]
    )
    latest["endpoint_minus_earlier"] = earlier_pairs
    return latest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("--pilot", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--causal", action="store_true")
    args = cli.parse_args()
    check(not args.out.exists(), "choose an unused report path")
    save(args.out, causal(args.private) if args.causal else endpoint(args.private, args.pilot))

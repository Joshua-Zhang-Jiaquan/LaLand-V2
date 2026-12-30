"""Rebuild the development roster and propose a frozen shortlist without scheduling."""

import argparse
import json
import os
from pathlib import Path
import math

from analysis_dev import objectives, screens
from campaign import matrix
from data import check, read, sha
from evaluate import DOMAINS, panel
from evaluation.long_context import digest, is_hash
from finalist_dev import bridge, profiler, reports, records
from ops import controller
from phase_d_parent import roster
from training import config, audit
from . import clock, linear

VERSION = "development-nomination-v1"
ANCHOR = "17-lexical"
PUBLIC = Path(__file__).resolve().parents[3] / "results/icml2027"
LEGACY = "8ecdaac1fe03fc67e51a929888ce80db8e649a07b1942aaed2f6da9a7e79be20"


def register(public):
    decision = read(public / "objective/objectives.json")
    anchor = read(public / "screens/anchor.json")
    check(digest(anchor) == roster.ANCHOR and digest(decision) == roster.OBJECTIVES
          and matrix.check_objective(decision) == screens.SUBJECT and anchor["anchor"] == ANCHOR,
          "changed historical decisions")
    return decision, matrix.catalog(ANCHOR)


def legacy(public, decisions):
    entries = {}
    for label, (a, r, w) in objectives.DESIGN.items():
        name = f"obj-{label}-s42"
        path = public / "objective" / (name + ".json")
        trace = read(path)
        receipt = trace["receipt"]
        check(trace["seed"] == 42 and trace["world"] == 8 and trace["step"] == clock.SCREEN
              and trace["split"] == "development" and trace["positions"] == 268435456
              and receipt["id"] == name and receipt["release"] == LEGACY
              and trace["checkpoint"] == decisions["checkpoints"][label],
              "unverified objective screen")
        entries[name] = dict(
            status="complete", step=512, seed=42, positions=268435456, checkpoint=trace["checkpoint"],
            audit=sha(path), release=LEGACY,
            variant=digest(dict(model="legacy_b", answer_norm=a, router_norm=r,
                                answer_weight=w, router_weight=.05)))
    return entries


def result(snapshot, record):
    check(snapshot["aggregate"] == digest(record) and snapshot["status"] == "complete"
          and snapshot["step"] == 512 and snapshot["positions"] == 268435456
          and snapshot["seed"] == 42 and snapshot["id"] == record["recipe"]["id"]
          and snapshot["variant"] == reports.variant(record["recipe"])
          and type(snapshot["qualified"]) is bool, "unmatched snapshot")
    dev = record["intervals"][-1]["development"]
    check(dev["retrieve"] is True and dev["split"] == "development"
          and not dev["linked"]["oracle"] and dev["span"] == 16384,
          "unregistered scoring mode")
    values = snapshot["score"]
    domains = values["nll"]
    net = values["net"]
    check(set(domains) == set(DOMAINS) and set(net) == set(DOMAINS[:2])
          and all(math.isfinite(n) and n > 0 for n in domains.values())
          and all(type(n) is int and -20 <= n <= 20 for n in net.values()),
          "missing language or key measurements")
    nll = sum(domains.values()) / 4
    check(math.isclose(nll, dev["causal"]) and all(
        dev["domains"][k]["net"] == net[k] for k in net), "unpaired scores")
    return dict(
        name=snapshot["id"], nll=nll, net_count=sum(net.values()),
        linked_nll=values["linked_causal"], rounds=snapshot["rounds"],
        qualified=snapshot["qualified"], profile=snapshot["profile"],
        prep=snapshot["teacher_hours"], checkpoint=snapshot["checkpoint"],
        short={k: dev["domains"][k]["short"]["nll"] for k in DOMAINS},
        net=net, region={k: dev["domains"][k]["region_hit"] for k in net},
        trainer_hours=snapshot["hours"], scheduled_hours=snapshot["scheduler_hours"],
        rate=record["profiles"][0]["profile"]["training_throughput"],
    )


def order(items):
    """Use exposure-matched results only. No teacher-free clock ranking."""
    seen = set()
    for x in items:
        check(x["name"] not in seen and type(x["qualified"]) is bool
              and type(x["rounds"]) is int and x["rounds"] in (1, 2, 4)
              and all(type(x[k]) in (float, int) and math.isfinite(x[k]) and x[k] > 0
                      for k in ("nll", "linked_nll", "rate"))
              and type(x["net_count"]) is int and -40 <= x["net_count"] <= 40,
              "malformed ranking input")
        seen.add(x["name"])

    def rank(x):
        return (x["nll"], -x["net_count"], x["linked_nll"], -x["rate"], x["name"])

    def recall(x):
        return (-x["net_count"], x["nll"], x["linked_nll"], -x["rate"], x["name"])

    paths, chosen = {}, []
    for name, multi in (("loop", True), ("single", False)):
        group = [x for x in items if x["qualified"] and (x["rounds"] > 1) == multi]
        values = sorted(group, key=rank)
        paths[name] = [x["name"] for x in values]
        if values:
            chosen.append(values[0]["name"])
        if len(values) > 1:
            chosen.append(min(values[1:], key=recall)["name"])
    return paths, sorted(chosen)


def failure(outcome, name, label, arch):
    spec = matrix.experiment(label, arch, screens.SUBJECT)
    check(set(outcome) == {"id", "status", "spec", "audit", "release"}
          and outcome["id"] == name and outcome["spec"] == digest(spec)
          and outcome["status"] in ("held", "failed") and is_hash(outcome["audit"])
          and screens.screen_origin(label, arch)[1] == outcome["release"],
          "uncommitted failed or held arm")
    return dict(status=outcome["status"], seed=42, audit=outcome["audit"],
                release=outcome["release"],
                variant=reports.variant(config.Recipe(**spec["config"]).fixed()))


def review(public, exceptions=None):
    exceptions = {} if exceptions is None else exceptions
    check(type(exceptions) is dict, "invalid exception registry")
    decision, catalog = register(public)
    other = legacy(public, decision)
    candidates, waiting = [], []
    allowed = {f"s{k}-s42" for k in catalog}
    check(set(exceptions) <= allowed, "foreign exception")
    for label, arch in catalog.items():
        name = f"s{label}-s42"
        f = public / "screens" / (name + ".json")
        if name in exceptions:
            check(not f.exists(), "a published result cannot be omitted")
            other[name] = failure(exceptions[name], name, label, arch)
        elif f.exists():
            candidates.append((name, label, arch, f))
        else:
            waiting.append(name)
    check(len(candidates) + len(other) + len(waiting) == 38, "incomplete roster")
    return candidates, other, waiting


def observe(private, public, releases, candidates, *, authenticate):
    output, specs, rates, summaries = {}, {}, {}, []
    for name, label, arch, path in candidates:
        folder = private / "results" / name
        saved = private / "screen" / "reports" / path.name
        check(sha(saved) == sha(path), "different public and private screen reports")
        record = read(saved)
        spec = matrix.experiment(label, arch, screens.SUBJECT)
        recipe = config.Recipe(**spec["config"]).fixed()
        check(record["recipe"] == recipe, "changed campaign variant")
        if authenticate:
            screens.verify_screen(private, saved.parent, label, arch)
            check(read(folder / "latest.json")["step"] == 512
                  and (folder / "status").read_text().strip() == "complete",
                  "must precede any continuation")
            meta = audit.receipt(folder, 512)
            teacher = audit.receipt(private / "results/obj-a1r1-s42", 128) if spec.get("teacher") else None
        else:
            # Preview may inspect signed-off screen sidecars, never supply a proposal from them.
            meta = read(folder / "step-000512.json")
            teacher = read(private / "results/obj-a1r1-s42/step-000128.json") if spec.get("teacher") else None
        screen = linear.snapshot(record, meta, releases, expected_report=digest(record), teacher=teacher)
        check((screen["commit"], screen["release"]) == screens.screen_origin(label, arch)
              and screen["source"] == screens.TRAINERS[recipe["model"]], "release identity")
        summaries.append(result(screen, record))
        output[name], specs[name] = screen, spec
        if screen["qualified"]:
            log = folder / "training.jsonl"
            costs = folder / "cost.jsonl"
            train_bytes, cost_bytes = log.read_bytes(), costs.read_bytes()
            train_hash, cost_hash = sha(log), sha(costs)
            trace = records.timeline(train_bytes, cost_bytes, expected_training=train_hash,
                                     expected_costs=cost_hash)
            check(len(trace["hours"]) == 512 and trace["hours"][-1] == screen["hours"]
                  and trace["exits"]["512"] == screen["exit_hours"], "clock mismatch")
            rates[name] = clock.rate(screen, [json.loads(line) for line in train_bytes.splitlines()])
            summaries[-1].update(training_sha256=train_hash, costs_sha256=cost_hash,
                                 timeline_sha256=digest(trace), rate_estimates=rates[name])
    return output, specs, rates, summaries


def readiness(waiting, paths):
    check(not waiting and paths["single"] and paths["loop"],
          "complete the register and qualify both roles first")


def proposal(private, data, *, public=PUBLIC, reviewed=None, exceptions=None):
    preview = reviewed is None
    available, other, waiting = review(public, exceptions)
    if not preview:
        check(not waiting, "unfinished roster")
    releases = config.releases(data)
    eligible, specs, rates, summaries = observe(
        private, public, releases, available, authenticate=not preview)
    paths, choices = order(summaries)
    manifest = profiler.workload(panel(data))
    report = dict(
        version=VERSION, split="development", prior_objectives=6, matched_cost=False,
        selection_ready=False, waiting=waiting,
        other={k: v["status"] for k, v in other.items()}, results=summaries,
        screen_commitments=digest(eligible), other_commitments=digest(other),
        language_order=paths, workload=digest(manifest), inventory=config.INVENTORY,
        order=reports.order_id(releases), implementation=source(),
        registered_failures=digest(exceptions or {}))
    if preview:
        return {"preview": report}
    readiness(waiting, paths)
    check(digest(report) == reviewed, "reviewed preview changed")
    clock_rule = clock.target({i: rates[i] for i in choices})
    lock = bridge.shortlist(eligible, choices, manifest, target_hours=clock_rule["target_hours"],
                            tolerance=clock.TOLERANCE, other=other)
    check(len(lock["screens"]) == 38 and len(lock["finalists"]) <= 4, "roster")
    return dict(preview=report, clock=clock_rule, shortlist=lock, commitment=digest(lock),
                specs={name: matrix.extend(specs[name]) for name in choices},
                pins=list(range(512, 2049, 128)), operator_review_required=True)


def source():
    root = Path(__file__).parent
    return digest({p.name: sha(p) for p in root.glob("*.py")})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("private", "data", "out"):
        cli.add_argument("--"+k, type=Path, required=True)
    cli.add_argument("--reviewed")
    cli.add_argument("--exceptions", type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    r = proposal(args.private, args.data, reviewed=args.reviewed,
                 exceptions=read(args.exceptions) if args.exceptions else {})
    controller.save(args.out, r, exclusive=True)
    print("preview", digest(r["preview"]), "waiting", len(r["preview"]["waiting"]))
    if "commitment" in r:
        print("proposed", r["commitment"])


if __name__ == "__main__":
    main()

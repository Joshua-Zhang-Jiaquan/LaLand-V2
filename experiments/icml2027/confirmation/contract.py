"""Prospectively bound identities for the paired comparison and its training histories."""

import hashlib
import math
from pathlib import Path

import numpy as np

import data
import evaluate
import model
from data import check
from evaluation import controls, decision, development, inference, long_context as memory, serving
from evaluation.long_context import digest, is_hash
from training import config, qualification
from . import secondary, stages


VERSION = "paired-exposure-v2"
ROLES = ("candidate", "control")
PRIVATE_PINS = ("intent", "language", "memory", "prompts")
SCALES = {"confirmation": "200m", "transfer": "1b"}


def analysis_id():
    """Hash the executable review and all local measurement dependencies, outside the tests."""
    files = {"confirmation/" + p.name: p for p in Path(__file__).parent.glob("*.py")}
    for module in (
        data,
        evaluate,
        model,
        controls,
        decision,
        development,
        inference,
        memory,
        serving,
        config,
        qualification,
    ):
        files[module.__name__] = Path(module.__file__)
    return digest({k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()})


def intent_id(lock):
    """Pre-case registration. The independent custodian supplies the case pins later."""
    return digest({k: v for k, v in lock.items() if k not in PRIVATE_PINS})


def prompt_id(memory_rows):
    fields = ("source", "prompt", "gap", "latest_gap", "span", "domain", "depth")
    return digest(sorted([[r[k] for k in fields] for r in memory_rows]))


def _measurement(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def verify_intent(lock, *, registered):
    """Validate the public protocol before the custodian creates private commitments."""
    stage = lock["stage"]
    check(
        is_hash(registered)
        and registered == intent_id(lock)
        and lock["extension"] == VERSION
        and lock["protocol"] == "paired-v1"
        and stage in SCALES
        and lock["scale"] == SCALES[stage],
        "changed preregistration or sealed comparison",
    )
    check(
        lock["analysis"] == analysis_id()
        and lock["schedule"] == stages.schedule_id()
        and lock["tokenizer"] == data.TOKENIZER
        and lock["inventory"] == config.INVENTORY
        and all(is_hash(lock[k]) for k in (*ROLES, "audit", "selection", "shortlist"))
        and lock["candidate"] != lock["control"],
        "unregistered implementation, data or model",
    )
    check(
        lock.get("previous") is None if stage == "confirmation" else is_hash(lock.get("previous")),
        "unexpected or missing earlier confirmation review",
    )
    check(
        lock["clock"] == "trainer_h100_hours"
        and _measurement(lock["trainer_hours"])
        and type(lock["hour_tolerance"]) in (float, int)
        and 0 <= lock["hour_tolerance"] <= 0.02,
        "unregistered cost rule",
    )
    runs = lock["runs"]
    seeds = decision.SEEDS[stage]
    check(
        set(runs) == {str(s) for s in seeds}
        and len({r["order"] for r in runs.values()}) == len(seeds)
        and all(is_hash(r["order"]) for r in runs.values()),
        "missing paired seed order",
    )
    ids = [r[role] for r in runs.values() for role in ROLES]
    check(
        all(type(i) is str and i.strip() for i in ids) and len(set(ids)) == len(ids),
        "missing or reused run ID",
    )
    for role in ROLES:
        spec = lock["models"][role]
        check(
            is_hash(spec["source"])
            and type(spec["parameters"]) is int
            and spec["parameters"] > 0
            and type(spec["rounds"]) is int
            and spec["decoder"] in ("diffusion", "ar")
            and spec["region_metric"] in ("coarse_top4", "shortlist_induced_top4", "unavailable"),
            "invalid registered model",
        )
    check(lock["models"]["candidate"]["region_metric"] != "unavailable", "unrouted candidate")
    a, b = (lock["models"][key] for key in ROLES)
    bands = lock["bands"]
    check(
        a["rounds"] >= 2
        and b["rounds"] == 1
        and type(bands) is list
        and len(bands) >= 2
        and bands[0] == 0
        and bands[-1] == 1
        and all(type(v) in (int, float) and math.isfinite(v) for v in bands)
        and all(x < y for x, y in zip(bands, bands[1:])),
        "invalid rounds or exposure bands",
    )
    settings = lock["serving"]
    check(
        settings["basis"] in decision.BASES
        and settings["efficient"] != lock["candidate"]
        and is_hash(settings["efficient"])
        and settings["grids"].keys() == runs.keys()
        and all(is_hash(v) for v in settings["grids"].values()),
        "missing or invalid serving commitments",
    )
    endpoints = secondary._registered(lock)
    if b["region_metric"] == "unavailable":
        check(
            not any(e["metric"] in memory.ROUTING for e in endpoints),
            "unavailable secondary routing",
        )
    return seeds


def verify_lock(lock, *, registered, expected):
    seeds = verify_intent(lock, registered=registered)
    check(
        registered == lock["intent"]
        and is_hash(expected)
        and expected == digest(lock)
        and all(is_hash(lock[k]) for k in PRIVATE_PINS),
        "changed preregistration or sealed comparison",
    )
    return seeds


def memory_design(inventory, lock):
    """Regenerate only metadata and deterministic offsets from the approved commitments."""
    inventory = list(inventory)
    manifest = memory.schedule(
        inventory,
        kind="constructed",
        split="confirmation",
        audit_sha256=lock["audit"],
        expected=lock["memory"],
    )
    locations = {}
    for spec in manifest["rows"]:
        n = spec["span"]
        p, q = memory._placement(n, spec["depth"], np.random.default_rng(spec["seed"]))
        locations[spec["source"]] = (n - 52 - p, n - 52 - q)
    families = {key for r in inventory for key in r["members"]}
    return manifest, locations, families


def _arm(arm, lock, seed, role, locations, families):
    run = lock["runs"][str(seed)]
    spec = lock["models"][role]
    t = arm["training"]
    check(
        arm["protocol"] == digest(lock)
        and arm["split"] == "confirmation"
        and t["run_id"] == run[role]
        and t["order"] == run["order"]
        and t["seed"] == seed
        and t["variant"] == lock[role]
        and all(t[k] == spec[k] for k in ("source", "parameters", "decoder", "rounds"))
        and type(t["parameters"]) is int
        and type(t["rounds"]) is int
        and type(t["positions"]) is int
        and type(t["step"]) is int
        and _measurement(t["executed_flops"])
        and _measurement(t["hours"]),
        "unregistered run or checkpoint",
    )
    check(
        arm["evaluator"] == lock["analysis"] and arm["tokenizer"] == lock["tokenizer"],
        "wrong scoring environment",
    )
    for r in arm["language"]:
        check(
            r["family"] not in families
            and r["source"] not in locations
            and type(r["bytes"]) is int
            and r["bytes"] > 0,
            "language and memory overlap or invalid byte count",
        )
    check(prompt_id(arm["memory"]) == lock["prompts"], "unregistered memory prompt")
    for r in arm["memory"]:
        check(
            type(r["gap"]) is int
            and type(r["latest_gap"]) is int
            and locations.get(r["source"]) == (r["gap"], r["latest_gap"])
            and r["region_metric"] == spec["region_metric"],
            "wrong binding offset, recency or region definition",
        )
        if r["region_metric"] != "unavailable":
            check(
                r["hit"] <= r["shortlist_hit"] <= r["candidate_hit"] <= r["retained"],
                "impossible route coverage",
            )


def verify_panels(comparisons, lock, *, inventory):
    manifest, locations, families = memory_design(inventory, lock)
    seeds = decision.SEEDS[lock["stage"]]
    seen = {}
    for basis in decision.BASES:
        check(tuple(p["seed"] for p in comparisons[basis]) == seeds, "unregistered seed")
        for pair in comparisons[basis]:
            for role in ROLES:
                arm = pair[role]
                _arm(arm, lock, pair["seed"], role, locations, families)
                t = arm["training"]
                key = (t["run_id"], t["step"])
                check(
                    seen.setdefault(t["checkpoint"], key) == key,
                    "checkpoint reused at another step",
                )
    return manifest


def _crossing(receipt, cost, lock):
    """Authenticate training.audit.match output. It uses the trainer clock, not scheduler billing."""
    target = lock["trainer_hours"]
    tol = lock["hour_tolerance"]
    check(
        receipt["requested_trainer_hours"] == target
        and receipt["tolerance"] == tol
        and len(receipt["checkpoints"]) == 2,
        "unregistered cost target",
    )
    raw = {x["id"]: x for x in receipt["checkpoints"]}
    times = []
    for role in ROLES:
        t = cost[role]["training"]
        cp = raw.get(t["run_id"])
        check(
            cp is not None
            and cp["step"] == t["step"]
            and cp["hours"] == t["hours"] >= target
            and cp["positions"] == t["positions"]
            and cp["sha256"] == t["checkpoint"]
            and cp["stage"] == decision.exposure(t["step"])["stage"],
            "changed matched-cost selection",
        )
        times.append(t["hours"])
    drift = max(times) / target - 1
    check(
        math.isclose(drift, receipt["max_relative_overshoot"], abs_tol=1e-12)
        and receipt["within_tolerance"] is (drift <= tol),
        "inconsistent overshoot receipt",
    )
    return dict(
        target=target,
        max_relative_overshoot=drift,
        within_target=drift <= tol,
        relative_difference=max(times) / min(times) - 1,
        both_exposed_524k=all(t["stage"] == len(stages.CAPS) - 1 for t in raw.values()),
    )


def histories(comparisons, lock, receipts):
    """Bind paired histories to separately attested stage and predeclared crossing records."""
    seeds = decision.SEEDS[lock["stage"]]
    check(set(receipts) == {str(s) for s in seeds}, "missing training history")
    result = []
    for final, cost in zip(comparisons["positions"], comparisons["gpu_hours"], strict=True):
        seed = final["seed"]
        record = receipts[str(seed)]
        crossing = _crossing(record["crossing"], cost, lock)
        row = dict(seed=seed, cost=crossing)
        for role in ROLES:
            a, b = final[role]["training"], cost[role]["training"]
            packet = record[role]
            check(
                a["cost_trace"] == b["cost_trace"] == packet["cost_trace"]
                and all(
                    packet[k] == a[k]
                    for k in ("seed", "variant", "source", "inventory", "order", "run_id")
                )
                and packet["stages"]
                and packet["stages"][-1]["checkpoint"] == a["checkpoint"]
                and packet["step128"]["region_metric"] == lock["models"][role]["region_metric"]
                and packet["step128"]["decoder"] == a["decoder"],
                "unrelated stage history",
            )
            if b["step"] < a["step"]:
                check(
                    b["hours"] < a["hours"] and b["executed_flops"] < a["executed_flops"],
                    "inconsistent cumulative costs",
                )
            for entry in packet["stages"]:
                if entry["step"] == b["step"]:
                    check(entry["checkpoint"] == b["checkpoint"], "changed boundary checkpoint")
            row[role] = stages.review(packet, expected_sha256=digest(packet))
        result.append(row)
    return result

"""Audit the transition from development screens to paired model selection."""

import math
from data import check
from evaluation import decision
from evaluation.long_context import digest, is_hash


VERSION = "finalist-selection-v1"


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _score(row, lock, basis):
    step = row["step"]
    check(
        type(step) is int
        and 512 <= step <= 2048
        and is_hash(row["checkpoint"])
        and row["positions"] == decision.exposure(step)["positions"]
        and row["split"] == "development"
        and row["oracle"] is False
        and row["panel"] == lock["panel"]
        and row["serving_workload"] == lock["serving_workload"],
        "changed evaluation or exposure",
    )
    check(
        row["nll"].keys() == set(decision.DOMAINS)
        and all(_positive(x) for x in row["nll"].values())
        and row["net"].keys() == set(decision.LANGUAGES)
        and all(type(x) is int and -20 <= x <= 20 for x in row["net"].values())
        and _positive(row["seconds_per_token"])
        and _positive(row["hours"])
        and type(row["teacher_hours"]) in (int, float)
        and math.isfinite(row["teacher_hours"])
        and row["teacher_hours"] >= 0,
        "incomplete development metric",
    )
    total = row["hours"] + row["teacher_hours"]
    if basis == "positions":
        check(step == 2048, "incomplete finalist")
    else:
        check(total >= lock["target_hours"], "pre-target checkpoint")
    return dict(
        step=step,
        hours=total,
        causal=sum(row["nll"].values()) / 4,
        net_exact=sum(row["net"].values()) / 40,
        seconds_per_token=row["seconds_per_token"],
    )


def score(packet, *, expected_sha256):
    """Use a predeclared shortlist and retain incomplete arms as explicit outcomes.

    The caller verifies the shortlist commitment before continuation and the full
    measurement packet independently afterwards.
    """
    lock = packet["shortlist"]
    screens = lock["screens"]
    finalists = lock["finalists"]
    check(
        lock["protocol"] == VERSION
        and digest(lock) == expected_sha256
        and lock["seed"] == 42
        and type(screens) is dict
        and 1 <= len(screens) <= 38
        and type(finalists) is list
        and 1 <= len(finalists) <= 4
        and len(set(finalists)) == len(finalists)
        and set(finalists) <= set(screens)
        and set(packet["results"]) == set(finalists)
        and type(lock["tolerance"]) in (int, float)
        and 0 <= lock["tolerance"] <= 0.02
        and _positive(lock["target_hours"])
        and all(is_hash(lock[k]) for k in ("panel", "serving_workload", "inventory", "order")),
        "unregistered selection or campaign limit",
    )
    seen = set()
    checkpoints = set()
    failed = []
    for name, run in screens.items():
        check(
            type(name) is str
            and name.strip()
            and run["seed"] == 42
            and all(is_hash(run[k]) for k in ("release", "variant"))
            and run["variant"] not in seen
            and run["status"] in ("complete", "held", "failed"),
            "invalid or duplicated screen",
        )
        seen.add(run["variant"])
        if run["status"] != "complete":
            check(name not in finalists, "ineligible finalist")
            failed.append(name)
            continue
        check(
            run["step"] == 512 and run["positions"] == 268435456 and is_hash(run["checkpoint"]),
            "invalid screen endpoint",
        )
        check(run["checkpoint"] not in checkpoints, "repeated screen checkpoint")
        checkpoints.add(run["checkpoint"])
    rows = {}
    incomplete = []
    for name in finalists:
        run = screens[name]
        result = packet["results"][name]
        check(
            all(result[k] == run[k] for k in ("seed", "release", "variant"))
            and result["from_checkpoint"] == run["checkpoint"]
            and result["order"] == lock["order"]
            and result["inventory"] == lock["inventory"]
            and result["status"] in ("complete", "held", "failed"),
            "changed finalist lineage",
        )
        if result["status"] != "complete":
            incomplete.append(name)
            continue
        check(
            type(run["rounds"]) is int and run["rounds"] >= 1 and run["qualified"] is True,
            "unqualified continuation",
        )
        for k in ("positions", "gpu_hours"):
            check(
                bool(result[k]["teacher_hours"]) == bool(run["teacher"]),
                "missing or unexpected teacher time",
            )
        if run["teacher"]:
            check(is_hash(run["teacher"]), "unregistered teacher")
        measured = {k: _score(result[k], lock, k) for k in decision.BASES}
        a, b = result["positions"], result["gpu_hours"]
        check(
            (b["step"] == a["step"] and a == b)
            or (
                b["step"] < a["step"]
                and b["checkpoint"] != a["checkpoint"]
                and measured["gpu_hours"]["hours"] < measured["positions"]["hours"]
            ),
            "changed finalist timepoint",
        )
        for point in [a] if a["step"] == b["step"] else [a, b]:
            if point["step"] == run["step"]:
                check(point["checkpoint"] == run["checkpoint"], "changed screen checkpoint")
            else:
                check(point["checkpoint"] not in checkpoints, "repeated finalist checkpoint")
                checkpoints.add(point["checkpoint"])
        rows[name] = dict(iterative=run["rounds"] >= 2, variant=run["variant"], **measured)

    hours = [r["gpu_hours"]["hours"] for r in rows.values()]
    overshoot = max(hours) / lock["target_hours"] - 1 if hours else None
    divergence = max(hours) / min(hours) - 1 if hours else None
    matched = bool(hours) and max(overshoot, divergence) <= lock["tolerance"] + 1e-12
    selected = {}
    for role in ("candidate", "control"):
        candidates = {
            n: (
                v["gpu_hours"]["causal"],
                -v["gpu_hours"]["net_exact"],
                v["gpu_hours"]["seconds_per_token"],
            )
            for n, v in rows.items()
            if v["iterative"] == (role == "candidate")
        }
        best = [n for n, k in candidates.items() if k == min(candidates.values())]
        selected[role] = rows[best[0]]["variant"] if matched and len(best) == 1 else None
    return dict(
        protocol=VERSION,
        shortlist=expected_sha256,
        results=digest(packet["results"]),
        screened=len(screens),
        screen_failures=sorted(failed),
        finalist_failures=sorted(incomplete),
        finalists=rows,
        matched_hours=matched,
        max_relative_overshoot=overshoot,
        relative_difference=divergence,
        selected=selected,
        review_required=True,
    )

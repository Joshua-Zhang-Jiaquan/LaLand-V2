"""Offline Qwen 9B snapshot verification and review of separately sealed paired measurements."""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmark_adapters.render import CODE, LONG, MATH, SOURCE_SHA256, fingerprint, source
from benchmarks.verify import EXPECTED, check
from evaluation.decision import DRAWS, SEED, digest, holm
from reference_audit import snapshot
from reference_audit.compare import profile

MODEL = "Qwen/Qwen3.5-9B-Base"
REVISION = "68c46c4b3498877f3ef123c856ecfde50c39f404"
NATIVE = 262144
EXTENDED = 524288
META = {
    "config.json": (3126, "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05"),
    "tokenizer.json": (12807196, snapshot.REFERENCE),
    "tokenizer_config.json": (
        16713,
        "3891e840d7dc5fca0af33d3a25083a735e36fe06214e3f707024820cb6b9f89c",
    ),
    snapshot.INDEX: (79657, "026b9d9fe03f19fd065f2a2f56a332c67640878106c0ca6be2f60c655ed5a8c1"),
}
SHARDS = {
    f"model.safetensors-{i:05d}-of-00004.safetensors": dict(size=size, sha256=sha)
    for i, (size, sha) in enumerate(
        [
            (5276436216, "862bf7bba8a50145d19d0ae463931fae515284024736592a73a336bc4dfa54ee"),
            (5335161576, "bace8e115e11ca93c22f0352a60d2fb0c76ac6d7d1c2993c143b7ad2b6c8868c"),
            (5368717376, "63a021ac0011cbfc66166e77103327a8b45dee95832e36551f6b4c3337448959"),
            (3325995704, "1a643bbed669266917b5058b5d3f660c03233599249ff7d8fd083decfe662ae0"),
        ],
        1,
    )
}


def rope(cap):
    check(type(cap) is int and (0 < cap <= NATIVE or cap == EXTENDED), "unsupported tier")
    settings = dict(
        mrope_interleaved=True,
        mrope_section=[11, 11, 10],
        rope_type="default",
        rope_theta=10000000,
        partial_rotary_factor=0.25,
    )
    if cap == EXTENDED:
        settings.update(rope_type="yarn", original_max_position_embeddings=NATIVE, factor=2.0)
    return settings


def verify_metadata(folder):
    folder = Path(folder)
    for name, (size, sha) in META.items():
        snapshot.verify_file(folder / name, dict(size=size, sha256=sha))
    snapshot.index_check(
        json.loads((folder / snapshot.INDEX).read_bytes()),
        dict(tensors=775, tensor_bytes=19306216416, shards=SHARDS),
    )
    config = json.loads((folder / "config.json").read_bytes())["text_config"]
    check(
        config["max_position_embeddings"] == NATIVE and config["rope_parameters"] == rope(NATIVE),
        "unexpected native configuration",
    )
    profile(folder / "tokenizer.json", snapshot.REFERENCE, snapshot.ASSIGNED)


def verify_snapshot(folder):
    """Require actual local shards. Metadata alone never returns this receipt."""
    verify_metadata(folder)
    snapshot.verify_shards(Path(folder), dict(shards=SHARDS))
    files = {name: dict(sha256=sha) for name, (_, sha) in META.items()}
    return dict(
        model=MODEL,
        revision=REVISION,
        tokenizer=snapshot.REFERENCE,
        checkpoint=snapshot.projected({**files, **SHARDS}),
    )


TEXT = ("english", "chinese", "math", "qa")
FAMILIES = {
    "language": TEXT,
    "long_native": LONG,
    "long_extended": ("retrieval_524k",),
    "knowledge": ("mmlu", "mmlu_pro", "ceval", "cmmlu"),
    "reasoning": (
        "hellaswag",
        "arc_easy",
        "arc_challenge",
        "piqa",
        "winogrande",
        "boolq",
        "openbookqa",
    ),
    "mathematics": MATH,
    "coding": (CODE,),
}
SUITES = set(EXPECTED) | set(TEXT) | {"retrieval_524k"}
CELLS = {f"{cap}/{batch}": (cap, batch) for cap in (NATIVE, EXTENDED) for batch in (1, 8)}
ROLES = ("candidate", "qwen")


def preflight(lock, *, registered, folder):
    """Verify an independently approved protocol and its offline model files before scoring."""
    check(digest(lock) == registered and lock["version"] == "qwen9b-v1", "untrusted plan")
    check(lock["qwen"] == verify_snapshot(folder), "reference identity")
    check(
        fingerprint(lock["candidate"])
        and lock["candidate"] != lock["qwen"]["checkpoint"]
        and lock["candidate_tokenizer"] == snapshot.NEX
        and type(lock["candidate_parameters"]) is type(lock["qwen_parameters"]) is int
        and 0 < lock["candidate_parameters"] < lock["qwen_parameters"] <= 9653104368,
        "need distinct, smaller candidate with registered tokenizer",
    )
    check(
        lock["source"] == SOURCE_SHA256
        and set(lock["panels"]) == SUITES
        and set(lock["workloads"]) == CELLS.keys()
        and all(fingerprint(v) for v in (*lock["panels"].values(), *lock["workloads"].values()))
        and all(
            fingerprint(lock[k])
            for k in (
                "prompts",
                "scorers",
                "exclusions",
                "output_limits",
                "contamination",
                "isolated_execution",
                "hardware",
                "loader",
            )
        ),
        "incomplete comparison lock",
    )
    for name in EXPECTED:
        source(name)
    for cap in (NATIVE, EXTENDED):
        probe = lock["validation"][str(cap)]
        check(
            digest(probe["rope"]) == digest(rope(cap))
            and type(probe["positions"]) is int
            and probe["positions"] == cap
            and probe["finite"] is True
            and probe["cache_parity"] is True
            and probe["loader"] == lock["loader"]
            and probe["checkpoint"] == lock["qwen"]["checkpoint"]
            and fingerprint(probe["receipt"]),
            "unverified reference runtime",
        )
    check(
        lock["validation"][str(NATIVE)]["receipt"] != lock["validation"][str(EXTENDED)]["receipt"],
        "require independent 524K validation",
    )


def _number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def _suite(name, results, pin):
    """Return per-cluster contributions to the paired, per-suite gain."""
    a, b = (results[r]["scores"][name] for r in ROLES)
    check(a and a.keys() == b.keys(), "unpaired measurements")
    panel = {k: v["case"] for k, v in a.items()}
    check(digest(panel) == pin, "changed or incomplete case inventory")
    totals = np.zeros(2)
    gains = defaultdict(float)
    denominator = 0
    for key in sorted(panel):
        case = panel[key]
        cluster = case["cluster"]
        check(
            digest(case) == digest(b[key]["case"])
            and all(fingerprint(x) for x in (key, cluster, case["prompt"], case["target"])),
            "unmatched case",
        )
        extended = name == "retrieval_524k"
        cap = EXTENDED if extended else NATIVE
        for role in ROLES:
            width = case["positions"][role]
            check(type(width) is int and 0 < width <= cap, "context overflow")
            if extended:
                distance = case["distance"][role]
                check(
                    width == cap and type(distance) is int and NATIVE < distance < width,
                    "requires independent far-distance measurements",
                )
        x, y = a[key]["value"], b[key]["value"]
        check(_number(x) and _number(y), "invalid score")
        if name in TEXT:
            n = case["target_bytes"]
            check(type(n) is int and n > 0, "invalid UTF-8 byte count")
            denominator += n
            x, y = x / math.log(2), y / math.log(2)
            gains[cluster] += y - x
        else:
            check(max(x, y) <= 1, "credit outside unit interval")
            denominator += 1
            gains[cluster] += x - y
        totals += x, y
    check(np.isfinite(totals).all(), "nonfinite aggregate")
    return (
        dict(zip(ROLES, (totals / denominator).tolist(), strict=True)),
        {k: v / denominator for k, v in gains.items()},
    )


def _family(suites, contributions):
    # Share a sign for every occurrence of the same underlying document.
    groups = defaultdict(float)
    for suite in suites:
        for cluster, value in contributions[suite].items():
            groups[cluster] += value / len(suites)
    x = np.array([groups[k] for k in sorted(groups)])
    observed = x.sum()
    rng = np.random.default_rng(SEED)
    extreme = 0
    block = max(1, min(100, 2_000_000 // len(x)))
    for start in range(0, DRAWS, block):
        signs = 2 * rng.integers(2, size=(min(block, DRAWS - start), len(x)), dtype=np.int8) - 1
        extreme += int(((signs * x).sum(1) >= observed).sum())
    return dict(gain=float(observed), p=(1 + extreme) / (1 + DRAWS), clusters=len(x))


def _performance(key, results, lock):
    cap, batch = CELLS[key]
    rows = {}
    for role in ROLES:
        run = results[role]["timings"][key]
        check(
            run["hardware"] == lock["hardware"]
            and run["workload"] == lock["workloads"][key]
            and run["batch"] == batch
            and run["cap"] == cap
            and run["scope"] == "end_to_end",
            "unmatched serving workload",
        )
        n, correct, gpus, peak = (run[k] for k in ("requests", "correct", "gpus", "peak_bytes"))
        check(
            all(type(x) is int for x in (n, correct, gpus, peak, run["batch"], run["cap"]))
            and n > 0
            and n % batch == 0
            and 0 <= correct <= n
            and 0 < gpus <= 8
            and peak > 0,
            "invalid serving counters",
        )
        sec, ttft, p50, p95 = (run[k] for k in ("seconds", "ttft", "p50", "p95"))
        check(
            all(_number(x) for x in (sec, ttft, p50, p95))
            and 0 < ttft <= p50 <= p95 <= sec
            and math.isfinite(n / sec)
            and math.isfinite(sec * gpus),
            "invalid latency",
        )
        rows[role] = dict(
            requests=n,
            gpus=gpus,
            requests_per_second=n / sec,
            peak_bytes=peak,
            ttft=ttft,
            p50=p50,
            p95=p95,
            gpu_seconds_per_correct=sec * gpus / correct if correct else None,
        )
    a, b = (rows[r] for r in ROLES)
    check(a["requests"] == b["requests"] and a["gpus"] == b["gpus"], "unpaired serving counts")
    speedup = a["requests_per_second"] / b["requests_per_second"]
    check(math.isfinite(speedup), "nonfinite speedup")
    return dict(**rows, speedup=speedup, passed=speedup >= 2 and a["peak_bytes"] <= b["peak_bytes"])


def review(lock, results, *, registered, expected, folder):
    """Review frozen, independently attested records. Return case-free statistics only."""
    preflight(lock, registered=registered, folder=folder)
    check(digest(results) == expected and set(results) <= set(ROLES), "untrusted results")
    for role in ROLES:
        row = results.get(role)
        if not row or row.get("status") != "complete":
            return dict(status="unresolved", role=role)
        checkpoint = lock[role] if role == "candidate" else lock[role]["checkpoint"]
        check(row["checkpoint"] == checkpoint and row["lock"] == registered, "unmatched execution")
        if (
            set(row.get("scores", {})) != SUITES
            or set(row.get("timings", {})) != CELLS.keys()
            or not all(row["scores"].values())
            or any(
                not run or run.get("status", "complete") != "complete"
                for run in row["timings"].values()
            )
        ):
            return dict(status="unresolved", role=role)
    scores, contributions = {}, {}
    for name in sorted(SUITES):
        scores[name], contributions[name] = _suite(name, results, lock["panels"][name])
    families = {k: _family(v, contributions) for k, v in FAMILIES.items()}
    adjusted = holm({k: row["p"] for k, row in families.items()}, FAMILIES)
    for k, row in families.items():
        row.update(holm=adjusted[k], passed=row["gain"] > 0 and adjusted[k] <= 0.05)
    costs = {k: _performance(k, results, lock) for k in CELLS}
    passed = all(scores[s]["candidate"] < scores[s]["qwen"] for s in TEXT) and all(
        x["passed"] for x in (*families.values(), *costs.values())
    )
    return dict(
        status="passed" if passed else "missed", suites=scores, families=families, costs=costs
    )

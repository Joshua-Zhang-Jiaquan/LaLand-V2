"""Recompute fixed-size request costs and exact answer denominators from blind outputs."""

import math
import torch

from confirmation import contract as co
from data import check
from evaluation import serving, decision
from evaluation.long_context import digest, is_hash
from .protocol import LIMIT, GRID, workload, keys, integer, positive, tokens, utc

CLOCKS = ("full_prefill_seconds", "request_seconds", "ttft", "prompt_seconds", "generation_seconds")
POWER = ("board_joules", "board_watts")
PEAKS = ("peak_allocated_bytes", "peak_reserved_bytes", "process_peak_rss_bytes")
PLACES = ("host", "device")
BASE = {
    "committed_tokens",
    "h2d_bytes",
    "d2h_bytes",
    "state_host_bytes",
    "state_device_bytes",
    "kv_host_bytes",
    "kv_device_bytes",
}
READS = {
    "inserted_pages",
    "index_queries",
    "index_candidates",
    "selected_pages",
    "candidate_misses",
    "cache_hits",
    "cache_misses",
    "staged_pages",
    "archive_host_bytes",
    "archive_device_bytes",
}
INDEX = {"index_capacity", "index_occupied", "index_host_bytes", "index_device_bytes"}
COPY = {"copy_id_host_bytes", "copy_id_device_bytes"}


def _meter(m, total, routed):
    check(
        type(m) is dict
        and BASE <= set(m) <= (BASE | READS | INDEX | COPY | {"copy_candidates"})
        and all(integer(x) for x in m.values())
        and m["committed_tokens"] == total
        and m["state_device_bytes"] > 0,
        "missing or malformed serving meter",
    )
    for group in (READS, INDEX, COPY):
        check(not group.intersection(m) or group.issubset(m), "partial meter group")
    for place in PLACES:
        check(
            all(
                m.get(f"{k}_{place}_bytes", 0) <= m[f"state_{place}_bytes"]
                for k in ("kv", "archive", "index", "copy_id")
            ),
            "inconsistent resident storage",
        )
    if routed or (INDEX | READS | COPY | {"copy_candidates"}).intersection(m):
        check(
            READS.issubset(m)
            and m["inserted_pages"] == total // 16
            and m["index_queries"] > 0
            and m["candidate_misses"] <= m["index_queries"]
            and m["selected_pages"] <= 2 * m["index_queries"]
            and m["cache_misses"] == m["staged_pages"]
            and (not m["staged_pages"] or m["h2d_bytes"] > 0)
            and m["archive_device_bytes"] + m["archive_host_bytes"] > 0,
            "impossible archive counters",
        )
    if "copy_candidates" in m:
        check(COPY.issubset(m), "missing copy storage accounting")
    if "index_capacity" in m:
        check(
            m["index_capacity"] >= m["index_occupied"]
            and m["index_capacity"] > 0
            and m["index_host_bytes"] + m["index_device_bytes"] >= 4 * m["index_capacity"],
            "impossible index occupancy",
        )


def _sample(s):
    keys(s, CLOCKS + POWER)
    elapsed = s["request_seconds"]
    check(
        all(positive(s[k]) for k in CLOCKS)
        and elapsed >= s["ttft"] >= s["prompt_seconds"]
        and math.isclose(s["generation_seconds"] + s["prompt_seconds"], elapsed, rel_tol=1e-12),
        "inconsistent elapsed times",
    )
    if any(s[k] is not None for k in POWER):
        check(
            all(positive(s[k]) for k in POWER)
            and math.isclose(s["board_joules"] / elapsed, s["board_watts"], rel_tol=1e-12),
            "inconsistent board energy",
        )


def _hardware(info, intent):
    keys(info, ("device", "gpus", "precision", "torch", "cuda"))
    check(
        digest(info) == intent["hardware"]
        and integer(info["gpus"])
        and info["gpus"] == 1
        and info["precision"] == "bf16"
        and all(type(info[k]) is str and info[k].strip() for k in ("device", "torch", "cuda"))
        and (
            info["device"] == "H100 fixture"
            if intent["fixture"]
            else info["device"].startswith("NVIDIA H100")
        ),
        "wrong serving platform",
    )


def _cell(c, checkpoint, spec, intent, routed):
    keys(
        c,
        (
            "version",
            "checkpoint",
            "hardware",
            "workload",
            "batch",
            "span",
            "request_tokens",
            "output_tokens",
            "warmups",
            "repeats",
            "samples",
            "summary",
            "meter",
            "output_sha256",
            *PEAKS,
        ),
    )
    _hardware(c["hardware"], intent)
    check(
        c["version"] == serving.VERSION
        and c["checkpoint"] == checkpoint
        and c["workload"] == workload(spec)
        and all(
            integer(c[k], 1) and c[k] == spec[k] for k in ("batch", "span", "warmups", "repeats")
        )
        and integer(c["request_tokens"])
        and c["request_tokens"] == c["span"] - LIMIT
        and integer(c["output_tokens"])
        and c["output_tokens"] == LIMIT
        and is_hash(c["output_sha256"])
        and type(c["samples"]) is list
        and len(c["samples"]) == c["repeats"]
        and all(integer(c[k], 1) for k in PEAKS)
        and c["peak_allocated_bytes"] <= c["peak_reserved_bytes"],
        "unmatched serving cell",
    )
    _meter(c["meter"], c["span"] * c["batch"], routed)
    for s in c["samples"]:
        _sample(s)
    correct = c["summary"]["correct_per_batch"]
    check(
        integer(correct)
        and correct <= c["batch"]
        and digest(c["summary"])
        == digest(serving.summary(c["samples"], c["batch"], LIMIT, correct, True)),
        "invalid serving denominator or summary",
    )


def _efficient(t, run, variant, spec):
    check(
        all(run[k] == spec[k] for k in ("source", "parameters", "decoder", "rounds"))
        and run["variant"] == variant
        and run["seed"] == t["seed"]
        and all(
            integer(run[k], 1)
            for k in ("seed", "step", "world", "rounds", "positions", "parameters")
        )
        and all(positive(run[k]) for k in ("hours", "executed_flops"))
        and type(run["run_id"]) is str
        and run["run_id"].strip(),
        "changed efficient control",
    )


def index(intent, lock, packet):
    """Resolve candidate and efficient control once per seed, before receiving any tokens."""
    settings = lock["serving"]
    basis = settings["basis"]
    separate = settings["efficient"] != lock["control"]
    grids = packet["timings"]
    keys(grids, lock["runs"])
    models = [
        p[r]["training"] for b in decision.BASES for p in packet["comparisons"][b] for r in co.ROLES
    ]
    used = {k: {m[k] for m in models} for k in ("checkpoint", "run_id", "cost_trace")}
    result = {}
    for pair in packet["comparisons"][basis]:
        seed = str(pair["seed"])
        grid = grids[seed]
        keys(grid, (*co.ROLES, "efficient_training") if separate else co.ROLES)
        a = pair["candidate"]["training"]
        b = grid["efficient_training"] if separate else pair["control"]["training"]
        _efficient(a, b, settings["efficient"], intent["efficient"])
        if separate:
            for k, values in used.items():
                check(b[k] not in values, "reused independent control")
                values.add(b[k])
        check(
            decision.training_match(a, b, basis, lock["bands"], lock["hour_tolerance"])["matched"],
            "unmatched serving models",
        )
        for role, run in zip(co.ROLES, (a, b), strict=True):
            cells = grid[role]
            check(type(cells) is list and len(cells) == len(GRID), "incomplete serving grid")
            by_key = {(r["span"], r["batch"]): r for r in cells}
            check(by_key.keys() == set(GRID), "duplicate serving entry")
            routed = role == "candidate" or intent["efficient"]["region_metric"] != "unavailable"
            cp = run["checkpoint"]
            check(cp not in result, "repeated serving checkpoint")
            result[cp] = {}
            for spec in intent["workloads"][seed]:
                c = by_key[spec["span"], spec["batch"]]
                _cell(c, cp, spec, intent, routed)
                result[cp][c["workload"]] = (c, spec)
    return result


def check_clock(indexed, receipt):
    """Each call serializes its passes. Separate calls can overlap on different workers."""
    seconds = (utc(receipt["completed_at"]) - utc(receipt["started_at"])).total_seconds()
    for grid in indexed.values():
        for c, _ in grid.values():
            observed = sum(s["full_prefill_seconds"] + s["request_seconds"] for s in c["samples"])
            check(observed < seconds + 1, "cell exceeds measurement window")


def _matrix(rows, batch, width):
    check(type(rows) is list and len(rows) == batch, "wrong serving batch")
    for row in rows:
        tokens(row, width)


def check_outputs(indexed, outputs):
    keys(outputs, indexed)
    for cp, grid in indexed.items():
        keys(outputs[cp], grid)
        for w, (c, spec) in grid.items():
            pred = outputs[cp][w]
            _matrix(pred, spec["batch"], LIMIT)
            check(digest(pred) == c["output_sha256"], "changed serving predictions")


def grade(indexed, outputs, targets):
    check_outputs(indexed, outputs)
    keys(targets, {k for grid in indexed.values() for k in grid})
    costs = {}
    for cp, grid in indexed.items():
        costs[cp] = {}
        for w, (c, spec) in grid.items():
            gold, pred = targets[w], outputs[cp][w]
            b, width = spec["batch"], spec["width"]
            _matrix(gold, b, width)
            check(
                serving._tensor_identity(torch.tensor(gold, dtype=torch.long, device="cpu"))
                == spec["target"],
                "changed serving tokens",
            )
            correct = sum(row[:width] == answer for row, answer in zip(pred, gold, strict=True))
            summary = serving.summary(c["samples"], b, LIMIT, correct, True)
            check(digest(c["summary"]) == digest(summary), "changed serving accuracy")
            generation = sum(s["generation_seconds"] for s in c["samples"])
            costs[cp][c["span"], b] = dict(
                **{k: c[k] for k in (*PEAKS, "meter", "warmups", "repeats")},
                answer_tokens=width,
                **summary,
                generation_gpu_seconds_per_correct=(
                    generation / (correct * c["repeats"]) if correct else None
                ),
            )
    return costs


def aggregate(verified, costs):
    """Keep timings for each predeclared pair. Remove all checkpoint and workload IDs."""
    check(not verified["pending"], "missing serving comparison")
    pairs = []
    for grid in verified["grid"].values():
        check(grid["complete_meter"], "missing serving accounting")
        cells = []
        for row in grid["cells"]:
            key = row["span"], row["batch"]
            cells.append(
                dict(
                    **row,
                    candidate=costs[grid["candidate"]][key],
                    efficient=costs[grid["control"]][key],
                )
            )
        pairs.append(
            dict(
                prefill_exponents=grid["prefill_exponents"],
                power_complete=grid["power_available"],
                cells=cells,
            )
        )
    return dict(
        pairs=pairs,
        within_budget=verified["within_budget"],
        prefill_target=verified["prefill_target"],
    )

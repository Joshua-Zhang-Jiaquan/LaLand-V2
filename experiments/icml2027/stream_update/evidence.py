"""Paired full-update speed, with separate first/second order measurements."""

import math
import struct
from functools import lru_cache
from dataclasses import replace
from transfer_readiness import capacity
from data import check
from long_training import contract as c, evidence
from transfer_qualify import protocol as pinned
from vocab_qualify.verify import bootstrap

VERSION = "s17-generated-stream-comparison-v1"
STEPS = 120
CARD_COUNT = 8
WARMUP = 20
MARGIN = 300
POSITIONS = 524288
MODES = ("original", "reuse")
UNIT = 1 << 30
SCORES = (
    "objective",
    "answers",
    "answer_count",
    "denoise",
    "router",
    "background",
    "state_loss",
    "grad",
    "lr",
)
PROFILE = (
    "seconds",
    "throughput",
    "peak_board_fraction",
    "mean_board_fraction",
    "mean_gpu_busy",
    "allocated_gib",
    "reserved_gib",
    "board_gib",
)


def recipe():
    r = replace(capacity.recipes(capacity.ANCHOR)[1], policy=None)
    check(
        capacity.ANCHOR == "17-lexical"
        and r.architecture["size"] == "1b"
        and r.teacher_sha256 is None
        and r.stream == {}
        and r.seed == 45
        and r.model == "research"
        and r.answer_norm
        and r.answer_weight == 0.05
        and r.router_weight == r.state_weight == 0,
        "wrong generated operator",
    )
    return r


@lru_cache(maxsize=1)
def learning_rates():
    r = recipe()
    return tuple(r.lr(i, c.TOKENS[i]) for i in range(1, STEPS + 1))


def loss_digest(row):
    return c.digest([struct.pack(">d", float(row[k])).hex() for k in SCORES])


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def validate_update(row, step, expected):
    check(
        set(row)
        == set(SCORES) | set(PROFILE) | {"width", "batch", "step", "input_sha256", "packed"}
        and (row["step"], row["input_sha256"], row["width"], row["batch"], row["packed"])
        == (step, expected, 16384, 32, None)
        and all(type(row[k]) is int for k in ("step", "width", "batch", "answer_count"))
        and row["answer_count"] == 512,
        "unexpected training shape",
    )
    check(
        all(number(row[k]) for k in (*SCORES, *PROFILE) if k != "mean_gpu_busy")
        and (
            row["mean_gpu_busy"] is None
            or (number(row["mean_gpu_busy"]) and 0 <= row["mean_gpu_busy"] <= 1)
        )
        and row["lr"] == learning_rates()[step - 1]
        and row["grad"] > 0
        and row["denoise"] >= 0
        and row["answers"] >= 0
        and row["router"] == row["state_loss"] == 0
        and math.isclose(
            row["objective"], 0.95 * row["denoise"] + 0.05 * row["answers"], rel_tol=1e-13
        )
        and 0 < row["seconds"]
        and math.isclose(row["seconds"] * row["throughput"], POSITIONS, rel_tol=1e-10)
        and 0 < row["allocated_gib"] <= row["reserved_gib"] <= row["board_gib"]
        and 0 < row["mean_board_fraction"] <= row["peak_board_fraction"] < evidence.LIMIT,
        "invalid numerical, time or memory evidence",
    )


def check_state(v, step):
    check(
        set(v) == {"step", "parameter_tensors", "model", "groups", "moments", "gradients"}
        and type(v["step"]) is int
        and v["step"] == step
        and type(v["parameter_tensors"]) is int
        and v["parameter_tensors"] > 0
        and all(c.is_hash(v[k]) for k in ("model", "groups"))
        and all(c.is_hash(v[k]) if step else v[k] is None for k in ("moments", "gradients")),
        "invalid full-state fingerprint",
    )


def latest_end(v):
    return max(v["end_ns"], v["start_ns"] + v["duration_ns"])


def validate(v, pins, addresses):
    check(
        set(v)
        == {
            "version",
            "software",
            "devices",
            "allocation",
            "deadline",
            "mode",
            "rows",
            "replayed",
            "state",
            "snapshot",
            "start_ns",
            "end_ns",
            "duration_ns",
            "row_casts",
            "cuda_uuid_sha256",
            "bf16",
        }
        and v["version"] == VERSION
        and v["software"] == pins
        and v["bf16"] is True
        and c.is_hash(v["allocation"])
        and v["mode"] in MODES
        and len(v["devices"])
        == len(v["cuda_uuid_sha256"])
        == len(set(v["cuda_uuid_sha256"]))
        == CARD_COUNT
        and all(c.is_hash(x) for x in v["cuda_uuid_sha256"]),
        "different probe or resource identity",
    )
    for j, dev in enumerate(v["devices"]):
        pinned.device(dev, j)
    check(
        len(v["rows"]) == len(addresses) == STEPS
        and len(set(addresses)) == STEPS
        and all(c.is_hash(x) for x in addresses),
        "incomplete trajectory",
    )
    for step, (row, a) in enumerate(zip(v["rows"], addresses, strict=True), 1):
        validate_update(row, step, a)
    validate_update(v["replayed"], 2, addresses[1])
    check(loss_digest(v["rows"][1]) == loss_digest(v["replayed"]), "restart metric drift")
    original = v["mode"] == "original"
    check(
        (
            (v["row_casts"] is None)
            if original
            else (
                len(v["row_casts"]) == CARD_COUNT
                and all(type(x) is int and x == (STEPS + 1) * 4 for x in v["row_casts"])
            )
        ),
        "wrong row scope count",
    )
    s = v["state"]
    check(
        set(s) == {"initial", "one", "restored", "two", "repeated", "final"}
        and s["two"] == s["repeated"]
        and s["restored"] == dict(s["one"], gradients=None),
        "checkpoint state drift",
    )
    for k, step in (("initial", 0), ("one", 1), ("two", 2), ("final", STEPS)):
        check_state(s[k], step)
        check(s[k]["parameter_tensors"] == pins["tensors"], "parameter drift")
    check(
        len({s[k]["model"] for k in ("initial", "one", "two", "final")}) == 4,
        "model did not change",
    )
    check(
        set(v["snapshot"]) == {"bytes", "sha256"}
        and c.is_hash(v["snapshot"]["sha256"])
        and type(v["snapshot"]["bytes"]) is int
        and pins["state_bytes"] <= v["snapshot"]["bytes"] <= pins["state_bytes"] + (32 << 20),
        "invalid step-one payload",
    )
    elapsed = sum(r["seconds"] for r in v["rows"]) + v["replayed"]["seconds"]
    check(
        all(type(v[k]) is int and v[k] > 0 for k in ("start_ns", "end_ns", "duration_ns"))
        and type(v["deadline"]) is int
        and latest_end(v) < (v["deadline"] - MARGIN) * 10**9
        and v["start_ns"] < v["end_ns"]
        and abs(v["end_ns"] - v["start_ns"] - v["duration_ns"]) < 2 * 10**9
        and v["duration_ns"] >= elapsed * 10**9,
        "impossible wall interval",
    )
    sizes = [d["total_bytes"] / UNIT for d in v["devices"]]
    for r in v["rows"] + [v["replayed"]]:
        check(
            r["allocated_gib"] * UNIT >= pins["min_allocated_bytes"]
            and r["reserved_gib"] <= 0.947 * max(sizes) + 1.0e-6
            and min(sizes) - 1.0e-6
            <= r["board_gib"] / r["peak_board_fraction"]
            <= max(sizes) + 1.0e-6,
            "inconsistent card size",
        )


def metrics(v):
    rows = v["rows"][WARMUP:]
    busy = [r["mean_gpu_busy"] for r in rows if r["mean_gpu_busy"] is not None]
    return dict(
        elapsed_h100_hours=v["duration_ns"] * CARD_COUNT / (3600 * 1e9),
        positions_per_second=len(rows) * POSITIONS / sum(r["seconds"] for r in rows),
        board_peak=max(r["peak_board_fraction"] for r in v["rows"] + [v["replayed"]]),
        board_mean=sum(r["mean_board_fraction"] for r in rows) / len(rows),
        mean_gpu_busy=sum(busy) / len(busy) if len(busy) == len(rows) else None,
        busy_coverage=len(busy),
        max_reserved_gib=max(r["reserved_gib"] for r in rows),
    )


def compare(pair, pins, addresses):
    check(len(pair) == 2 and {v["mode"] for v in pair} == set(MODES), "need both modes")
    for v in pair:
        validate(v, pins, addresses)
    first, last = pair
    check(
        latest_end(first) <= last["start_ns"]
        and first["deadline"] == last["deadline"]
        and first["snapshot"]["sha256"] != last["snapshot"]["sha256"]
        and all(first[k] == last[k] for k in ("allocation", "devices", "cuda_uuid_sha256")),
        "mixed hardware, repeated snapshot or overlapping attempts",
    )
    check(
        first["state"] == last["state"]
        and all(
            loss_digest(a) == loss_digest(b)
            for a, b in zip(first["rows"], last["rows"], strict=True)
        ),
        "cross-mode state or training metric drift",
    )
    a, b = (next(v for v in pair if v["mode"] == m) for m in MODES)
    x, y = ([r["seconds"] for r in v["rows"][WARMUP:]] for v in (a, b))
    speed = sum(x) / sum(y) - 1
    ci = bootstrap(x, y, 20271229)
    return dict(
        first=first["mode"],
        original=metrics(a),
        reuse=metrics(b),
        fractional_speedup=speed,
        block_interval95=ci,
        meets_time_criterion=speed >= 0.02 and ci[0] > 0,
    )


def replicate(first, second, pins, addresses):
    trials = [compare(pair, pins, addresses) for pair in (first, second)]
    check(
        first[0]["allocation"] != second[0]["allocation"]
        and len({v["snapshot"]["sha256"] for pair in (first, second) for v in pair}) == 4
        and first[0]["state"]["initial"] == second[0]["state"]["initial"]
        and trials[0]["first"] != trials[1]["first"]
        and latest_end(first[-1]) <= second[0]["start_ns"],
        "need independent reversed allocations",
    )
    return dict(
        trials=trials,
        time_criterion_repeated=all(t["meets_time_criterion"] for t in trials),
        synthetic=True,
        approved=False,
        training_dispatch=False,
    )

"""Reconcile a sampled ATen operator census against frozen screen profiles."""

from collections import Counter
import json
from pathlib import Path
import re

from control_panel.verify import REQUESTS, check, encode, finite, member, sha
from profile_audit.check import FIELDS, STAGES, TERMS, VERSION, unique

SCHEMA = "control-attention-account-v1"
SOURCES = "3c4f21e2be3608961a660335e46bd64f77a9dee93d1c3412c446d748b6d6b475"
FILES = (
    "controls/attention.py",
    "controls/config.py",
    "controls/network.py",
    "training/attention.py",
    "training/execution.py",
    "training/objective.py",
    "training/train.py",
)
WORLD, ROWS, WIDTH, HEADS, D, LAYERS = 8, 32, 16384, 10, 64, 28
N = ROWS * WIDTH
PHASES = STAGES - {"targets"}
RECOMPUTE = "backward_grad_enabled"
RECT, SAVED = "fused_attention_rectangle_flops", "fused_causal_savings_estimate"
FUSED = "aten._scaled_dot_product_cudnn_attention"
HEADER = dict(version=VERSION, world=WORLD, width=WIDTH, batch=ROWS, positions=N, step=2)


def load(raw):
    def reject(_):
        raise ValueError("nonfinite JSON")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)


def geometry(slot):
    # One packed forward per rank, no prior cache. The control forwards all
    # layers and checkpoints only the suffix after the kept prefix.
    check(slot in (34, 35), "unknown control")
    if slot == 34:
        keep, tile, keys, group = 12, WIDTH, WIDTH, 1
        legal = modeled = WIDTH * (WIDTH + 1) // 2
        mask = "upper_left"
    else:
        keep, tile, window = 6, 128, 1024
        keys = window + tile - 1
        group = max(1, (1 << 24) // (ROWS // WORLD * HEADS * tile * keys))
        legal = WIDTH * window - window * (window - 1) // 2
        modeled = WIDTH * keys
        mask = "rectangle"
    tiles = WIDTH // tile
    calls = (tiles + group - 1) // group
    stages = {}
    for phase in ("forward", RECOMPUTE, "backward"):
        layers = LAYERS - keep if phase == RECOMPUTE else LAYERS
        # Backward reconstructs QK and computes four gradient products.
        per_pair = (10 if phase == "backward" else 4) * D
        factor = ROWS * HEADS * layers * per_pair
        stages[phase] = dict(
            calls=WORLD * layers * calls,
            matrix_flops=factor * modeled,
            rectangle_flops=factor * WIDTH * keys,
        )
    return dict(
        backend="cuDNN",
        dtype="bfloat16",
        layers=LAYERS,
        query_heads=HEADS,
        kv_heads=2,
        head_width=D,
        window=1024 if slot == 35 else None,
        mask=mask,
        keep_layers=keep,
        query_tile=tile,
        keys_per_tile=keys,
        tiles_per_call=group,
        visible_pairs_per_head=legal,
        counted_pairs_per_head=modeled,
        phases=stages,
        total={k: sum(row[k] for row in stages.values()) for k in stages["forward"]},
    )


def counter(row):
    check(
        type(row) is dict
        and row.keys() <= FIELDS
        and all(type(v) is int and v >= 0 for v in row.values())
        and row.get("calls", 0) > 0,
        "invalid counters",
    )


def totals(phases, shape):
    check(type(phases) is dict and phases.keys() == PHASES, "wrong phases")
    for phase, row in phases.items():
        counter(row)
        fused = shape["phases"].get(phase)
        flops = fused["matrix_flops"] if fused else 0
        rectangle = fused["rectangle_flops"] if fused else 0
        check(
            row.get(RECT, 0) == rectangle
            and row.get(SAVED, 0) == rectangle - flops
            and (
                row.get("matrix_flops", 0) > flops and row["calls"] > fused["calls"]
                if fused
                else not row.get("matrix_flops")
            ),
            "wrong phase geometry",
        )
    return {k: sum(row.get(k, 0) for row in phases.values()) for k in FIELDS}


def trace(raw, pin, shape):
    check(sha(raw) == pin, "execution digest mismatch")
    record = load(raw)
    check(
        record.keys()
        == HEADER.keys()
        | {"instrumented_seconds", "replay_seconds", "workers", "operators", "phases", "total"}
        and encode({k: record[k] for k in HEADER}) == encode(HEADER)
        and all(
            finite(record[k]) and record[k] > 0 for k in ("instrumented_seconds", "replay_seconds")
        ),
        "wrong execution sample",
    )
    # reduce_ops already merged rank operators. Sum that table by phase again.
    phases = {}
    check(record["operators"].keys() == PHASES, "operator phases")
    for phase, operators in record["operators"].items():
        phases[phase] = Counter()
        expected = shape["phases"].get(phase)
        suffix = "_backward" if phase == "backward" else ""
        key = f"{FUSED}{suffix}.{shape['mask']}.bfloat16"
        for op, row in operators.items():
            counter(row)
            phases[phase].update(row)
            if "attention" in op or row.get(RECT) or row.get(SAVED):
                check(expected and op == key, "different attention backend or phase")
        if expected:
            row = operators.get(key, {})
            per_pair = (10 if phase == "backward" else 4) * D
            check(
                row.get("calls") == expected["calls"]
                and row.get("matrix_flops") == expected["matrix_flops"]
                and row.get(RECT) == expected["rectangle_flops"]
                and row.get("nonlinear_calls") == expected["matrix_flops"] // per_pair
                and not row.get("unmodeled_float_outputs"),
                "fused attention counts",
            )
    phases = {phase: dict(row) for phase, row in phases.items()}
    check(encode(phases) == encode(record["phases"]), "operator sum mismatch")
    total = totals(phases, shape)
    check(encode(total) == encode(record["total"]), "phase sum mismatch")
    workers = record["workers"]
    check(
        len(workers) == WORLD
        and all(
            type(w["rank"]) is int
            and w["rank"] == i
            and type(w["matrix_flops"]) is int
            and w["matrix_flops"] > 0
            for i, w in enumerate(workers)
        )
        and sum(w["matrix_flops"] for w in workers) == total["matrix_flops"],
        "worker sum mismatch",
    )
    return phases


def screen(reports, slot, root, prior):
    raw = (reports / (REQUESTS[slot][0] + ".json")).read_bytes()
    report = load(raw)
    run = member(slot, raw)
    shape = geometry(slot)
    check(
        run["params"] == 199675520
        and report["recipe"]["policy"] == [shape["keep_layers"], 1024, 65]
        and len(report["profiles"]) == 1,
        "unexpected control profile",
    )
    record = report["profiles"][0]
    replay, profile, cost = (record[k] for k in ("replay", "profile", "cost"))
    pin = replay["execution_sha256"]
    samples = replay["checks"]
    check(
        re.fullmatch("[0-9a-f]{64}", pin) and replay["step"] == 2 and len(samples) == WORLD,
        "wrong replay identity",
    )
    for row in samples:
        diffs = row["loss_differences"]
        check(
            row["values"] == 49 * (6 * LAYERS + 3)
            and diffs.keys() == TERMS
            and all(finite(v) and v >= 0 for v in [row["max_abs"], *diffs.values()]),
            "invalid replay",
        )
    phases = (
        trace((root / "execution-16384.json").read_bytes(), pin, shape)
        if root is not None
        else prior["phases"]
    )
    total = totals(phases, shape)
    unit = total["matrix_flops"] / N
    rate = run["profile_positions_per_second"]
    check(
        profile["stage"] == 0
        and cost["version"] == VERSION
        and cost["width"] == WIDTH
        and cost["world"] == WORLD
        and cost["sample_step"] == 2
        and cost["sampled_positions"] == N
        and cost["measured_positions_per_second"] == rate
        and cost["matrix_flops_per_position"] == unit
        and cost["unmasked_matrix_flops_per_position"] == unit + total[SAVED] / N
        and cost["estimated_global_matrix_tflops"] == unit * rate / 1e12
        and cost["estimated_per_gpu_matrix_tflops"] == unit * rate / 1e12 / WORLD,
        "profile mismatch",
    )
    return dict(
        arm=run["arm"],
        report_sha256=run["report"],
        execution_sha256=pin,
        measured_positions_per_second=rate,
        attention=shape,
        phases=phases,
        total=total,
    )


def _account(reports, dense, window, prior=None):
    root = Path(__file__).resolve().parents[1]
    manifest = "".join(f"{sha((root/p).read_bytes())}  {p}\n" for p in FILES)
    check(sha(manifest.encode()) == SOURCES, "accounting sources changed")
    a = screen(reports, 34, dense, prior["dense"] if prior else None)
    b = screen(reports, 35, window, prior["window"] if prior else None)
    check(a["execution_sha256"] != b["execution_sha256"], "reused execution")
    attn = {k: b["attention"]["total"][k] / v for k, v in a["attention"]["total"].items()}
    return dict(
        schema=SCHEMA,
        sources_sha256=SOURCES,
        sample=HEADER,
        profile=dict(first=21, last=120, warmup=20, measured=100),
        dense=a,
        window=b,
        window_over_dense=dict(
            attention=attn,
            matrix_flops=b["total"]["matrix_flops"] / a["total"]["matrix_flops"],
            measured_positions_per_second=b["measured_positions_per_second"]
            / a["measured_positions_per_second"],
        ),
    )


def build(reports, dense, window):
    return encode(_account(reports, dense, window))


def verify(raw, reports, *, sha256, dense=None, window=None):
    check(sha(raw) == sha256, "aggregate digest mismatch")
    check((dense is None) == (window is None), "both trace roots required")
    expected = _account(reports, dense, window, load(raw) if dense is None else None)
    check(raw == encode(expected), "changed aggregate")
    return sha256

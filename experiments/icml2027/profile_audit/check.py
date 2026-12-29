"""Validate four aggregate receipts. Never open checkpoints or row-level logs."""

import hashlib
import json
import math
import statistics
from pathlib import Path

from .geometry import (
    BLOCK,
    CHUNK,
    D,
    KV,
    N,
    VOCAB,
    ROWS,
    WIDTH,
    WORLD,
    calls,
    ce,
    matrices,
    parameters,
)

VERSION = "icml2027-execution-v2"
TERMS = {"answers", "denoise", "grad", "objective", "router", "state_loss"}
FIELDS = {
    "calls",
    "matrix_flops",
    "scalar_flops_estimate",
    "nonlinear_calls",
    "unmodeled_float_outputs",
    "fused_attention_rectangle_flops",
    "fused_causal_savings_estimate",
}
STAGES = {
    "inputs",
    "targets",
    "forward",
    "backward",
    "backward_grad_enabled",
    "clip",
    "optimizer",
}
OPS = ("aten.mm.bfloat16", "aten.addmm.bfloat16", "aten.bmm.float32")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y):
    return (
        type(x) in (float, int)
        and math.isfinite(x)
        and math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)
    )


def unique(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, "duplicate receipt field")
        result[k] = v
    return result


def read(root, name, digest=None):
    raw = (root / (name + ".json")).read_bytes()
    if digest is not None:
        require(hashlib.sha256(raw).hexdigest() == digest, "execution digest mismatch")
    return json.loads(raw, object_pairs_hook=unique)


def check_totals(a):
    phases, ops, total = a["phases"], a["operators"], a["total"]
    require(set(phases) == set(ops) == STAGES and set(total) == FIELDS, "counter schema")
    for row in [total, *phases.values(), *(r for rows in ops.values() for r in rows.values())]:
        require(
            set(row) <= FIELDS and all(type(v) is int and v >= 0 for v in row.values()),
            "invalid counter",
        )
    for field in FIELDS:
        for phase, entries in ops.items():
            require(
                sum(op.get(field, 0) for op in entries.values()) == phases[phase].get(field, 0),
                "operator sum mismatch",
            )
        require(
            sum(phase.get(field, 0) for phase in phases.values()) == total[field],
            "phase sum mismatch",
        )
    require(
        total["fused_attention_rectangle_flops"] == total["fused_causal_savings_estimate"] == 0,
        "different attention path",
    )
    return total["matrix_flops"]


def check_geometry(a, pointer):
    ops = a["operators"]

    def active(phase):
        # The unreduced NLL operation records one scalar per scored target.
        row = ops[phase]["aten.nll_loss_forward"]
        return row["scalar_flops_estimate"], row["calls"]

    targets, chunks = active("forward")
    repeated, replay_chunks = active("backward_grad_enabled")
    require(
        0 < repeated < targets <= N
        and 0 <= chunks * CHUNK - targets < WORLD * CHUNK
        and 0 <= replay_chunks * CHUNK - repeated < WORLD * CHUNK
        and targets - repeated == (chunks - replay_chunks) * CHUNK,
        "implausible CE chunks",
    )
    nll = ops["backward"]["aten.nll_loss_backward"]
    require(
        nll["scalar_flops_estimate"] == targets and nll["calls"] == chunks, "NLL backward count"
    )
    # Cross-check the CE exposure independently from log-softmax reductions.
    # The evidence router scores 2 positive, 16 shortlist and 16 fallback
    # pages per block. Copy adds a 32-way pointer for every slot.
    extra = N if pointer else 0
    scores = targets * VOCAB + N // BLOCK * 34 + extra * BLOCK
    rows = targets + N // BLOCK + extra
    reductions = chunks + WORLD * (1 + int(pointer))
    for phase, elements, count, batches in (
        ("forward", scores, rows, reductions),
        ("backward", scores, rows, reductions),
        ("backward_grad_enabled", repeated * VOCAB, repeated, replay_chunks),
    ):
        backward = phase == "backward"
        op = ops[phase]["aten._log_softmax_backward_data" if backward else "aten._log_softmax"]
        require(
            op["nonlinear_calls"] == elements + (0 if backward else count)
            and op["scalar_flops_estimate"] == 3 * elements - count
            and op["calls"] == batches,
            "log-softmax geometry",
        )
    geom = matrices(targets, repeated, pointer)
    expected_calls = calls(chunks, replay_chunks, pointer)
    for phase, entries in ops.items():
        for op, row in entries.items():
            if row.get("matrix_flops", 0):
                require(phase in geom and op in OPS, "unexpected matrix operation")
        if phase not in geom:
            continue
        observed = [entries.get(k, {}) for k in OPS]
        require(
            tuple(r.get("calls", 0) for r in observed) == expected_calls[phase],
            "matrix call count",
        )
        mm, addmm, bmm = (r.get("matrix_flops", 0) for r in observed)
        require(
            addmm == (2 * N * D if pointer and phase == "forward" else 0),
            "pointer gate arithmetic",
        )
        require((mm + addmm, bmm) == geom[phase], "closed-form matrix mismatch")
    return geom, targets, repeated


def check_workers(a, replay, pointer, full):
    workers = a["workers"]
    require(
        len(workers) == WORLD and sorted(w["rank"] for w in workers) == list(range(WORLD)),
        "invalid workers",
    )
    samples = replay["checks"]
    count, tensors = parameters(pointer)
    require(len(samples) == WORLD, "replay workers")
    for row in samples:
        # 16 samples of each parameter and moment, one optimizer step. The copy
        # gate bias has only one element rather than sixteen.
        require(row["values"] == 49 * tensors - (45 if pointer else 0), "replay sample size")
        residuals = row["loss_differences"]
        require(
            set(residuals) == TERMS
            and all(v == 0 for v in [row["max_abs"], *residuals.values()]),
            "nonzero replay sample difference",
        )
    expected = {
        "parameters": 4 * count,
        "gradients": 4 * count,
        "buffers": 0,
        "teacher": 0,
        "optimizer": 8 * count + 4 * tensors,
    }
    rank_flops = [w["matrix_flops"] for w in workers]
    require(sum(rank_flops) == full, "worker sum mismatch")
    no_ce = sum(sum(p) for p in matrices(0, 0, pointer).values()) // WORLD
    for w in workers:
        require(w["logical_bytes"] == expected, "model or optimizer size")
        units = w["matrix_flops"] - no_ce
        require(
            type(units) is int and 0 < units <= ce(N // WORLD * 4) and units % ce(1) == 0,
            "worker matrix residual",
        )
        require(0 < w["allocated_peak_bytes"] <= w["reserved_peak_bytes"], "allocator accounting")
        timing = w["instrumented_phase_seconds"]
        require(
            set(timing) == STAGES - {"backward_grad_enabled"}
            and all(math.isfinite(t) and t >= 0 for t in timing.values()),
            "invalid worker intervals",
        )
        sample = w["mass_audit"]
        require(
            sample["batches"] == 1
            and sample["eps_multiple"] == 16
            and sample["coordinates"] == (N // WORLD // BLOCK - 2 * ROWS // WORLD) * 2 * KV,
            "memory sample shape",
        )
        require(
            0 <= sample["nonfinite"] <= sample["flagged"] <= sample["coordinates"]
            and 0 <= sample["nonpositive"] <= sample["flagged"],
            "memory sample counts",
        )
    return dict(
        parameters=count,
        peak_allocated_gib_trace=max(w["allocated_peak_bytes"] for w in workers) / 2**30,
        mean_traced_ms={
            key: statistics.mean(w["instrumented_phase_seconds"][key] for w in workers) * 1000
            for key in sorted(STAGES - {"backward_grad_enabled"})
        },
        rank_max_over_min_matrix=max(rank_flops) / min(rank_flops),
        sampled_memory={
            key: sum(w["mass_audit"][key] for w in workers)
            for key in ("coordinates", "flagged", "nonpositive", "nonfinite")
        },
        sampled_replay_values_per_rank=samples[0]["values"],
        sampled_replay_exact=True,
    )


def check_profile(a, p, c, full):
    require(
        a["version"] == c["version"] == VERSION
        and a["world"] == c["world"] == WORLD
        and a["width"] == c["width"] == p["width"] == WIDTH
        and a["batch"] == ROWS
        and a["positions"] == c["sampled_positions"] == N
        and c["sample_step"] == 2,
        "execution identity",
    )
    require(
        (p["first"], p["last"], p["measured"], p["warmup"], p["stage"]) == (21, 120, 100, 20, 0)
        and p["gpu_busy_samples"] == 100,
        "profile window",
    )
    for field in ("training_throughput", "median_seconds", "median_throughput", "trainer_hours"):
        require(math.isfinite(p[field]) and p[field] > 0, "invalid timing")
    require(
        0 < p["peak_reserved_gib"] <= p["peak_board_gib"]
        and 0 < p["mean_board_fraction"] <= p["peak_board_fraction"] <= 1
        and 0 <= p["mean_gpu_busy"] <= 1,
        "invalid utilization",
    )
    unit = full / N
    tps = p["training_throughput"]
    check_values = {
        "matrix_flops_per_position": unit,
        "unmasked_matrix_flops_per_position": unit,
        "estimated_global_matrix_tflops": unit * tps / 1e12,
        "estimated_per_gpu_matrix_tflops": unit * tps / WORLD / 1e12,
        "measured_positions_per_second": tps,
        "measured_peak_board_gib": p["peak_board_gib"],
        "mean_board_fraction": p["mean_board_fraction"],
        "mean_gpu_busy": p["mean_gpu_busy"],
    }
    require(all(close(c[k], v) for k, v in check_values.items()), "rate mismatch")


def audit_screen(root, pointer=False):
    root = Path(root)
    replay = read(root, "replay-16384")
    require(isinstance(replay["execution_sha256"], str), "missing execution digest")
    a = read(root, "execution-16384", replay["execution_sha256"])
    p = read(root, "profile")
    cost = read(root, "cost-profile-16384")
    require(a["step"] == replay["step"] == 2, "replay step")
    full = check_totals(a)
    check_profile(a, p, cost, full)
    geom, targets, repeats = check_geometry(a, pointer)
    workers = check_workers(a, replay, pointer, full)
    replay_flops = sum(geom["backward_grad_enabled"])
    bf16 = sum(row[0] for row in geom.values())
    factor = p["training_throughput"] / N / WORLD / 1e12
    return dict(
        variant="pointer" if pointer else "evidence",
        **workers,
        step=2,
        positions=N,
        world=WORLD,
        ce_targets=targets,
        ce_replayed_targets=repeats,
        matrix_flops=full,
        matrix_flops_per_position=full / N,
        matrix_by_phase={key: dict(bfloat16=bf, float32=fp) for key, (bf, fp) in geom.items()},
        replay_share=replay_flops / full,
        ce_projection_share=(3 * ce(targets) + ce(repeats)) / full,
        unmodeled_float_outputs=a["total"]["unmodeled_float_outputs"],
        measured_positions_per_second=p["training_throughput"],
        positions_per_trainer_second=N * p["measured"] * WORLD / (3600 * p["trainer_hours"]),
        estimated_matrix_tflops_per_gpu=dict(
            including_replay=full * factor,
            excluding_grad_enabled_replay=(full - replay_flops) * factor,
            bfloat16=bf16 * factor,
            float32=(full - bf16) * factor,
        ),
        mean_nvml_busy=p["mean_gpu_busy"],
        mean_end_board_fraction=p["mean_board_fraction"],
        peak_reserved_gib=p["peak_reserved_gib"],
        estimated_peak_board_gib=p["peak_board_gib"],
    )


def audit_pair(evidence, pointer):
    a, b = audit_screen(evidence), audit_screen(pointer, True)
    fields = ("ce_targets", "ce_replayed_targets")
    require(all(a[k] == b[k] for k in fields), "different CE exposures")
    delta = (b["matrix_flops"] - a["matrix_flops"]) // N
    require(delta == 311_040, "unexpected pointer increment")
    return dict(
        schema="packed-16k-audit-v1",
        evidence=a,
        pointer=b,
        pointer_matrix_flops_per_position=delta,
    )

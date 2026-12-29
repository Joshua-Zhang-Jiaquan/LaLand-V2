"""Validate measured full-topology synthetic 16K path evidence before extrapolation."""

import math

import torch

from data import check
from confirmation_training import runtime
from long_training import contract as c, evidence as ev
from training import execution, qualification
from transfer_readiness import capacity, protocol

VERSION = "transfer-path-v1"
PATHS = ("packed", "stream")
SIZE = 16384 * 32
INPUT = "4f22c201a1468b8c597564d42284ced1fd32a0d2cf35f8fa0280eea15d120354"


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _topology(arm):
    _, r = capacity.recipes(arm["label"])
    with torch.device("meta"):
        m = r.build()
    gradients = sum(min(p.numel(), 16) for p in m.parameters() if p.requires_grad)
    memory = arm["memory"]
    check(
        memory["trainable_tensors"] == sum(p.requires_grad for p in m.parameters()),
        "wrong optimizer groups",
    )
    logical = dict(
        parameters=memory["weights_bytes"],
        buffers=memory["buffers_bytes"],
        gradients=memory["gradients_bytes"],
        optimizer=memory["optimizer_bytes"],
        teacher=memory["frozen_teacher_bytes"],
    )
    return r, logical, gradients, gradients * 3 + memory["trainable_tensors"]


def _trajectory(row, index, recipe, packed, previous, traced):
    n = row["seconds"]
    check(
        set(row)
        == ev.ERRORS
        | {
            "background",
            "step",
            "hours",
            "stage",
            "batch",
            "width",
            "packed",
            "answer_count",
            "lr",
            "seconds",
            "throughput",
            "allocated_gib",
            "board_gib",
            "reserved_gib",
            "peak_board_fraction",
            "mean_board_fraction",
            "mean_gpu_busy",
            "input_sha256",
        }
        and row["step"] == index
        and row["stage"] == 0
        and row["batch"] == 32
        and row["width"] == 16384
        and row["packed"] == (recipe.policy if packed else None)
        and type(row["answer_count"]) is int
        and row["answer_count"] == 512
        and all(ev.finite(row[k]) for k in ev.ERRORS | {"background"})
        and positive(row["objective"])
        and positive(row["grad"])
        and math.isclose(row["lr"], recipe.lr(index, SIZE * index), rel_tol=1e-10)
        and positive(n)
        and positive(row["throughput"])
        and math.isclose(row["throughput"] * n, SIZE, rel_tol=1e-8)
        and positive(row["hours"])
        and (row["hours"] - previous) * 3600 / 8 + 1e-5 >= n + traced,
        "invalid 16K timing, loss, gradient, schedule or layout",
    )
    check(
        0 < row["allocated_gib"] <= row["reserved_gib"] <= row["board_gib"]
        and 0 < row["mean_board_fraction"] <= row["peak_board_fraction"] < ev.LIMIT
        and (row["mean_gpu_busy"] is None or 0 <= row["mean_gpu_busy"] <= 1),
        "missing or unsafe calibration memory",
    )
    return row["hours"]


def _trial(data, mode, topology):
    recipe, logical, gradients, values = topology
    check(
        set(data)
        == {"input_sha256", "checkpoint_sha256", "rows", "profile", "execution", "replay"}
        and c.is_hash(data["input_sha256"])
        and c.is_hash(data["checkpoint_sha256"])
        and len(data["rows"]) == 120,
        "missing generated trajectory or restart receipt",
    )
    hours = 0.0
    expected = runtime.history(capacity.SCHEDULE, 120)
    for i, (row, address) in enumerate(zip(data["rows"], expected, strict=True), 1):
        check(row["input_sha256"] == address, "wrong synthetic schedule address")
        traced = data["execution"]["instrumented_seconds"] if i == 2 else 0.0
        hours = _trajectory(row, i, recipe, mode == "packed", hours, traced)
    measured = qualification.summarize(data["rows"], 0)
    work, replay = data["execution"], data["replay"]
    check(
        c.digest(measured) == c.digest(data["profile"])
        and measured["trainer_hours"] > 0
        and work["version"] == execution.VERSION
        and positive(work["instrumented_seconds"])
        and work["replay_seconds"] == data["rows"][1]["seconds"]
        and set(replay)
        == {"step", "checks", "execution_sha256", "input_sha256", "checkpoint_sha256"}
        and replay["input_sha256"] == data["rows"][1]["input_sha256"]
        and replay["checkpoint_sha256"] == data["checkpoint_sha256"]
        and replay["execution_sha256"] == c.digest(work),
        "wrong profile, replay or execution identity",
    )
    cfg = recipe.architecture
    ev.verify_replay(replay, work, cfg, 0)
    for w, checkrow in zip(work["workers"], replay["checks"], strict=True):
        check(
            w["logical_bytes"] == logical
            and w["matrix_flops"] > 0
            and sum(logical.values()) <= w["allocated_peak_bytes"] <= w["reserved_peak_bytes"]
            and all(
                positive(w["instrumented_phase_seconds"][k])
                for k in ("forward", "backward", "optimizer")
            )
            and checkrow["values"] == values
            and checkrow["gradient_values"] == gradients
            and ev.finite(checkrow["gradient_max_abs"])
            and ev.finite(checkrow["tolerance_used"])
            and 0 <= checkrow["tolerance_used"] <= 1.000001
            and 0 < checkrow["peak_board_fraction"] < ev.LIMIT,
            "wrong 1B state, optimizer, clipped gradient or replay headroom",
        )
        if cfg.get("retrieval", "none") != "none" and cfg["correction"] in (
            "subtract",
            "surviving",
        ):
            mass = w["mass_audit"]
            check(
                mass["coordinates"] > 0
                and mass["eps_multiple"] == 16
                and mass["flagged"] == mass["nonfinite"] == mass["nonpositive"] == 0,
                "unsafe memory correction",
            )
    check(
        all(work["phases"][k]["matrix_flops"] > 0 for k in ("forward", "backward"))
        and (not logical["teacher"] or work["phases"]["targets"]["matrix_flops"] > 0)
        and work["phases"]["optimizer"]["nonlinear_calls"] == logical["gradients"] * 8 // 4,
        "incomplete operation trace",
    )
    return dict(
        measured=measured,
        measured_hours=hours,
        checkpoint_sha256=data["checkpoint_sha256"],
        execution_sha256=replay["execution_sha256"],
        observed_global_positions_per_second=measured["training_throughput"],
    )


def assess(data, arms, *, expected, producer, release):
    """Only a trusted operator supplies the three external commitments."""
    check(
        all(c.is_hash(k) for k in (expected, producer, release))
        and c.digest(data) == expected
        and set(data)
        == {
            "protocol",
            "release_sha256",
            "runtime_sha256",
            "producer_sha256",
            "world",
            "precision",
            "backend",
            "devices",
            "arms",
        }
        and data["protocol"] == VERSION
        and data["release_sha256"] == release
        and data["runtime_sha256"] == protocol.RUNTIME
        and data["producer_sha256"] == producer
        and data["world"] == len(data["devices"]) == 8
        and data["precision"] == "bf16"
        and data["backend"] == "nccl"
        and set(data["arms"]) == set(arms) == set(protocol.ROLES),
        "wrong measured path, program or backend",
    )
    check(capacity.pair(arms)["parameter_gate"], "size mismatch")
    for i, d in enumerate(data["devices"]):
        check(
            set(d) == {"rank", "device", "capability", "total_bytes"}
            and type(d["rank"]) is int
            and type(d["total_bytes"]) is int
            and d["rank"] == i
            and "H100" in d["device"]
            and "MIG" not in d["device"].upper()
            and d["capability"] == [9, 0]
            and 75 * capacity.GIB <= d["total_bytes"] <= 81 * capacity.GIB,
            "one eight-H100 80GB node required",
        )
    trajectories, checkpoints, profiles = set(), set(), {}
    for role in protocol.ROLES:
        value, arm = data["arms"][role], arms[role]
        check(
            set(value) == {"run_id", "variant", "config_sha256", "teacher_sha256", "paths"}
            and value["run_id"] == arm["run_id"]
            and value["variant"] == arm["transfer_variant"]
            and value["config_sha256"] == arm["config_sha256"]
            and value["teacher_sha256"] == arm["teacher"]
            and set(value["paths"]) == set(PATHS),
            "wrong measured model or path",
        )
        topology = _topology(arm)
        profiles[role] = {}
        for mode in PATHS:
            observations = value["paths"][mode]
            profiles[role][mode] = _trial(observations, mode, topology)
            trajectories.add(observations["input_sha256"])
            checkpoints.add(observations["checkpoint_sha256"])
    check(
        trajectories == {INPUT} and len(checkpoints) == 4, "unpaired trajectory or reused restart"
    )
    return dict(
        protocol=VERSION,
        measured_sha256=expected,
        producer_sha256=producer,
        release_sha256=release,
        runtime_sha256=protocol.RUNTIME,
        input_sha256=next(iter(trajectories)),
        profiles=profiles,
        measured_h100_hours=sum(
            x["measured_hours"] for v in profiles.values() for x in v.values()
        ),
        trained_quality_measured=False,
        serving_measured=False,
    )

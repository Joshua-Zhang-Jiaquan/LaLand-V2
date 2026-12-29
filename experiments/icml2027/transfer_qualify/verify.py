"""Case-free independent CPU replay of four operator receipts."""

import math

import torch

from data import check
from long_training import contract as c, evidence as ev
from training import execution, qualification

from . import fixture, protocol as p, scratch
from .worker import recipe_for


def replay_gate(arm, recipe, replay, work):
    """Discard early on a missing path, unsafe correction or incomplete execution trace."""
    ev.verify_replay(replay, work, recipe.architecture, 0)
    expected = arm["memory"]
    logical = {
        k: expected[v + "_bytes"]
        for k, v in (
            ("parameters", "weights"),
            ("buffers", "buffers"),
            ("gradients", "gradients"),
            ("optimizer", "optimizer"),
            ("teacher", "frozen_teacher"),
        )
    }
    with torch.device("meta"):
        model = recipe.build()
    gradients = sum(min(v.numel(), 16) for v in model.parameters() if v.requires_grad)
    values = 3 * gradients + expected["trainable_tensors"]
    check(
        all(work["phases"][k]["matrix_flops"] > 0 for k in ("forward", "backward"))
        and (not logical["teacher"] or work["phases"]["targets"]["matrix_flops"] > 0)
        and work["phases"]["optimizer"]["nonlinear_calls"] == expected["trainable"] * p.WORLD,
        "incomplete transfer work",
    )
    cfg = recipe.architecture
    for rank, (w, r) in enumerate(zip(work["workers"], replay["checks"], strict=True)):
        check(
            w["rank"] == rank
            and w["logical_bytes"] == logical
            and w["matrix_flops"] > 0
            and sum(logical.values()) <= w["allocated_peak_bytes"] <= w["reserved_peak_bytes"]
            and all(
                ev.finite(w["instrumented_phase_seconds"][k])
                and w["instrumented_phase_seconds"][k] > 0
                for k in ("forward", "backward", "optimizer")
            )
            and r["values"] == values
            and r["gradient_values"] == gradients
            and ev.finite(r["gradient_max_abs"])
            and ev.finite(r["tolerance_used"])
            and r["tolerance_used"] <= 1.000001
            and 0 < r["peak_board_fraction"] < ev.LIMIT,
            "invalid replay evidence",
        )
        if cfg.get("retrieval", "none") != "none" and cfg["correction"] in (
            "surviving",
            "subtract",
        ):
            m = w["mass_audit"]
            check(
                m["coordinates"] > 0
                and m["eps_multiple"] == 16
                and m["flagged"] == m["nonpositive"] == m["nonfinite"] == 0,
                "unsafe corrected mass",
            )


def validate(record, grant, role, mode):
    common = grant.common()
    name = p.slot(role, mode)
    arm = grant.arms[role]
    recipe = recipe_for(arm, mode)
    check(
        set(record)
        == set(common)
        | {
            "protocol",
            "devices",
            "meta",
            "decision_sha256",
            "observed_bf16_calls",
            "checkpoint_bytes",
            "restored_sample_sha256",
            "started_unix",
            "finished_unix",
            "elapsed_seconds",
            "path",
        }
        and record["protocol"] == p.RECEIPT
        and all(record[k] == v for k, v in common.items())
        and record["decision_sha256"] == grant.decision_sha256,
        "unrelated calibration receipt",
    )
    meta = record["meta"]
    check(
        set(meta)
        == {
            "protocol",
            "permit_sha256",
            "slot",
            "step",
            "input_sha256",
            "recipe_sha256",
            "arm",
            "initial_sample_sha256",
            "teacher_sample_sha256",
            "teacher_seed",
        }
        and meta["slot"] == name
        and type(meta["step"]) is int
        and meta["step"] == 1
        and meta["permit_sha256"] == grant.pin
        and meta["protocol"] == p.RECEIPT
        and meta["input_sha256"] == p.INPUT
        and meta["recipe_sha256"] == c.digest(recipe.fixed())
        and meta["arm"] == p.label(arm)
        and c.is_hash(meta["initial_sample_sha256"])
        and c.is_hash(record["restored_sample_sha256"])
        and meta["teacher_seed"] == (fixture.TEACHER_SEED if arm["teacher"] else None)
        and (
            c.is_hash(meta["teacher_sample_sha256"])
            if arm["teacher"]
            else meta["teacher_sample_sha256"] is None
        ),
        "different step-1 model, teacher, path or input",
    )
    expected = arm["memory"]["checkpoint_tensor_bytes"]
    check(
        type(record["checkpoint_bytes"]) is int
        and expected <= record["checkpoint_bytes"] <= expected + scratch.MAX_OVERHEAD,
        "wrong scratch checkpoint size",
    )
    for i, (device, calls) in enumerate(
        zip(record["devices"], record["observed_bf16_calls"], strict=True)
    ):
        p.device(device, i)
        check(type(calls) is int and calls > 0, "BF16 observation missing")
    check(len(record["devices"]) == p.WORLD, "incomplete device identity")
    start, end, seconds = (record[k] for k in ("started_unix", "finished_unix", "elapsed_seconds"))
    stop = grant.deadline(start) - p.MARGIN
    check(
        ev.finite(end)
        and ev.finite(seconds)
        and start < end < stop
        and 0 < seconds < stop - start
        and abs(end - start - seconds) <= 1.0,
        "reservation exceeded",
    )
    path = record["path"]
    check(
        set(path) == {"input_sha256", "checkpoint_sha256", "rows", "profile", "execution", "replay"}
        and path["input_sha256"] == p.INPUT
        and c.is_hash(path["checkpoint_sha256"]),
        "unverified payload",
    )
    rows = path["rows"]
    work = path["execution"]
    replay = path["replay"]
    check(
        set(replay) == {"step", "checks", "execution_sha256", "input_sha256", "checkpoint_sha256"}
        and replay["execution_sha256"] == c.digest(work)
        and replay["input_sha256"] == fixture.addresses()[1]
        and replay["checkpoint_sha256"] == path["checkpoint_sha256"]
        and work["version"] == execution.VERSION
        and work["replay_seconds"] == rows[1]["seconds"]
        and ev.finite(work["instrumented_seconds"])
        and work["instrumented_seconds"] > 0,
        "trace or restored trajectory changed",
    )
    replay_gate(arm, recipe, replay, work)
    previous = 0.0
    positions = fixture.WIDTH * fixture.BATCH
    for step, (row, address) in enumerate(zip(rows, fixture.addresses(), strict=True), 1):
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
            and row["input_sha256"] == address
            and (row["step"], row["stage"]) == (step, 0)
            and row["width"] == fixture.WIDTH
            and row["batch"] == fixture.BATCH
            and row["packed"] == recipe.policy
            and row["answer_count"] == 512
            and all(
                ev.finite(row[k])
                for k in ev.ERRORS | {"background", "hours", "seconds", "throughput"}
            )
            and row["grad"] > 0
            and row["objective"] > 0
            and math.isclose(row["lr"], recipe.lr(step, positions * step), rel_tol=1e-10)
            and math.isclose(row["seconds"] * row["throughput"], positions, rel_tol=1e-8)
            and 0 < row["allocated_gib"] <= row["reserved_gib"] <= row["board_gib"]
            and 0 < row["mean_board_fraction"] <= row["peak_board_fraction"] < ev.LIMIT
            and (row["mean_gpu_busy"] is None or 0 <= row["mean_gpu_busy"] <= 1),
            "incomplete, unsafe or changed synthetic update",
        )
        minimum = row["seconds"] + (work["instrumented_seconds"] if step == 2 else 0.0)
        current = row["hours"] * 3600 / p.WORLD
        check(
            previous + minimum <= current + 1e-5 and current <= seconds,
            "unaccounted training interval",
        )
        previous = current
    check(
        c.digest(path["profile"]) == c.digest(qualification.summarize(rows, 0)), "profile mismatch"
    )
    return path


def assemble(grant, records):
    from transfer_training import calibration

    check(set(records) == set(p.SLOTS), "missing or unexpected calibration path")
    arms = {}
    intervals = []
    devices = records[p.SLOTS[0]]["devices"]
    checkpoints = set()
    for role in p.ROLES:
        paths = {}
        identity = None
        for mode in p.MODES:
            rec = records[p.slot(role, mode)]
            paths[mode] = validate(rec, grant, role, mode)
            pair = tuple(
                rec["meta"][key] for key in ("initial_sample_sha256", "teacher_sample_sha256")
            )
            check(
                rec["devices"] == devices and (identity is None or pair == identity),
                "path hardware or generated initialization differs",
            )
            identity = pair
            checkpoints.add(paths[mode]["checkpoint_sha256"])
            intervals.append(
                (
                    rec["started_unix"],
                    max(rec["finished_unix"], rec["started_unix"] + rec["elapsed_seconds"]),
                )
            )
        arms[role] = dict(**p.label(grant.arms[role]), paths=paths)
    intervals.sort()
    check(
        len(checkpoints) == 4 and all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])),
        "reused restart or overlapping calibration windows",
    )
    data = dict(protocol=p.VERSION, **grant.common(), devices=devices, arms=arms)
    result = calibration.assess(
        data,
        grant.arms,
        expected=c.digest(data),
        producer=grant.producer_sha256,
        release=grant.release_sha256,
    )
    check(result["input_sha256"] == p.INPUT, "consumer input disagreement")
    return data, result


def offline(root, permit, pin, pins, expected=None):
    grant = p.load(permit, pin, root, assemble=True)
    check(
        set(pins) == set(p.SLOTS) and len(set(pins.values())) == 4, "four independent pins required"
    )
    lock = scratch.Scratch(root, None)
    try:
        lock.acquire(verify=expected is not None)
        records = {key: p.read_pin(root / key / scratch.RECORD, pins[key]) for key in p.SLOTS}
        data, report = assemble(grant, records)
        target = root / scratch.OUTPUT
        if expected is None:
            expected = scratch.publish(target, data)
        check(
            data == p.read_pin(target, expected) and c.digest(data) == expected,
            "calibration replay mismatch",
        )
        return dict(
            verified=True,
            calibration_sha256=expected,
            permit_sha256=pin,
            aggregate=report,
            training_authorized=False,
            scheduling_authorized=False,
        )
    finally:
        lock.close()

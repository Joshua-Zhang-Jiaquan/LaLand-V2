"""Independent CPU receipt replay. Output contains aggregate synthetic results only."""

import math
from pathlib import Path
from statistics import median

from data import check
from confirmation_schedule import plan
from long_training import contract as c

from . import fixtures as f, oracle, protocol as p


def number(v, *, positive=False):
    check(
        type(v) in (float, int) and math.isfinite(v) and (v > 0 if positive else v >= 0),
        "invalid measurement",
    )
    return v


def digest(v):
    check(c.is_hash(v), "missing digest")
    return v


def comparisons(evidence, require):
    noise = 0.0
    masks = set()
    for rank, worker in enumerate(evidence["workers"]):
        check(worker["rank"] == rank and len(worker["probes"]) == len(p.CASES), "rank inventory")
        for item, (label, step) in zip(worker["probes"], p.CASES, strict=True):
            expected = oracle.expected(label, step, rank)
            observed = item["observed"]
            digest(observed["word_sha256"])
            require(observed == expected, "input_or_philox")
            require(item["paired"] is True and item["regenerated"] is True, "mask_or_pair")
            require(item["finite"] is True and item["chunk_equal"] is True, "coordinate_replay")
            masks.add(digest(item["mask_sha256"]))
            noise = max(noise, number(item["normal_error"]))
    require(noise <= p.ABS_NOISE, "normal_conversion")
    require(len(masks) == p.WORLD * len(p.CASES), "repeated_mask")
    return dict(
        placements=p.WORLD * len(p.CASES),
        philox_words=p.WORLD * len(p.CASES) * 4 * p.GROUPS,
        max_abs_normal_error=noise,
        distinct_masks=len(masks),
    )


def reductions(workers, require):
    require(len({digest(w["initial_sha256"]) for w in workers}) == 1, "initialization")
    teacher = set()
    shape = {"objective", "denoise", "answers", "router", "state_loss", "grad"}
    replay = 0.0
    worst = 0.0
    local = set()
    counts, retained = [], []
    observer = 0.0
    for worker in workers:
        require(digest(worker["broadcast_sha256"]) == worker["initial_sha256"], "initial_broadcast")
        batches = worker["batches"]
        check(len(batches) == len(p.CALLS), "incomplete synchronized run")
        require(digest(worker["restored_sha256"]) == batches[0]["state_sha256"], "reload")
        ref = batches[0]["reference"]
        local.add(digest(batches[0]["local_sha256"]))
        require(number(ref["local_spread"]) > 0, "identical_local_gradients")
        norm = number(ref["native_norm"])
        expected = number(ref["expected_norm"])
        require(
            norm == batches[0]["loss"]["grad"]
            and math.isclose(norm, expected, rel_tol=p.GRAD_REL, abs_tol=p.GRAD_ABS),
            "gradient_norm",
        )
        require(number(ref["clip_error"]) <= p.GRAD_ABS + p.GRAD_REL, "clipped_reference")
        worst = max(worst, number(ref["tolerance_ratio"]))
        require(
            digest(worker["plain_restored_sha256"]) == batches[0]["state_sha256"], "plain_reload"
        )
        difference = worker["observer_effect"]
        number(difference["max_gradient_error"])
        observer = max(
            observer, number(difference["parameters_and_moments"]), number(difference["gradients"])
        )
        stats = worker["restart"]
        number(stats["max_gradient_error"])
        replay = max(replay, number(stats["parameters_and_moments"]), number(stats["gradients"]))
        for i, (row, step) in enumerate(zip(batches, p.CALLS, strict=True)):
            check(row["step"] == step and row["loss"].keys() == shape, "wrong synthetic update")
            require(row["address"] == oracle.rows(42, step)[-1], "training_permutation")
            require(
                type(row["bf16_calls"]) is int and row["bf16_calls"] == row["projections"] > 0,
                "precision",
            )
            require(row["teacher_frozen"] is True, "teacher_updated")
            teacher.add(digest(row["teacher_sha256"]))
            require(0 < number(row["gradient_norm"]) <= 1.00001, "gradient_clipping")
            number(row["wall_seconds"], positive=True)
            number(row["cuda_ms"], positive=True)
            if i == 1:
                check(
                    type(row["matrix_flops"]) is int and row["retained_matrix_flops"] is None,
                    "sampled work",
                )
                counts.append(number(row["matrix_flops"], positive=True))
            elif i == 3:
                check(
                    row["matrix_flops"] is None and row["retained_matrix_flops"] is None,
                    "plain reference must be unobserved",
                )
            else:
                check(row["matrix_flops"] is None, "unexpected trace")
                value = row["retained_matrix_flops"]
                check(type(value) is int and value > 0, "missing retained work")
                if i == 2:
                    require(value == batches[1]["matrix_flops"], "matrix_replay")
                retained.append(value)
            for value in row["loss"].values():
                number(value)
            require(
                row["loss"]["objective"] > 0 and row["loss"]["state_loss"] > 0,
                "inactive_objective",
            )
        for key in shape:
            x, y, z = (batches[i]["loss"][key] for i in (1, 2, 3))
            require(math.isclose(y, z, rel_tol=p.REPLAY_REL, abs_tol=p.REPLAY_ABS), "observer_loss")
            require(math.isclose(x, y, rel_tol=p.REPLAY_REL, abs_tol=p.REPLAY_ABS), "replay_loss")
    for i in range(len(p.CALLS)):
        for key in ("gradient_sha256", "state_sha256", "loss"):
            values = [w["batches"][i][key] for w in workers]
            if key != "loss":
                for v in values:
                    digest(v)
            require(all(v == values[0] for v in values), "rank_" + key)
    require(len(teacher) == 1, "teacher_identity")
    require(len(local) == p.WORLD, "rank_inputs")
    require(worst <= 1.000001, "reduction")
    require(replay <= 1.000001, "optimizer_replay")
    require(observer <= 1.000001, "observer_replay")
    return dict(
        distinct_local_gradients=len(local),
        reduction_tolerance_used=worst,
        restart_tolerance_used=replay,
        observer_tolerance_used=observer,
        sampled_forward_backward_matrix_flops=sum(counts),
        retained_matrix_flops=sum(retained),
    )


def timing(evidence, require):
    elapsed = number(evidence["wall_seconds"], positive=True)
    measurements = evidence["measurements"]
    check(len(measurements) == len(p.CALLS), "missing timing")
    times, wall, cuda, busy = [], [], [], []
    for i, row in enumerate(measurements):
        seconds = number(row["seconds"], positive=True)
        check(
            math.isclose(seconds * number(row["throughput"], positive=True), p.POSITIONS),
            "bad throughput",
        )
        check(
            0
            < number(row["allocated_gib"])
            <= number(row["reserved_gib"])
            <= number(row["board_gib"])
            and 0 < number(row["mean_board_fraction"]) <= 1
            and 0 < number(row["peak_board_fraction"]) <= 1,
            "memory telemetry",
        )
        require(row["peak_board_fraction"] < p.LIMIT, "board_headroom")
        if row["mean_gpu_busy"] is not None:
            check(number(row["mean_gpu_busy"]) <= 1, "activity telemetry")
        if p.CALLS[i] in p.PROFILE:
            times.append(seconds)
            wall.append(max(w["batches"][i]["wall_seconds"] for w in evidence["workers"]))
            cuda.append(max(w["batches"][i]["cuda_ms"] for w in evidence["workers"]))
            if row["mean_gpu_busy"] is not None:
                busy.append(row["mean_gpu_busy"])
    check(sum(times) <= elapsed and sum(wall) <= elapsed and len(times) == len(p.PROFILE), "clock")
    require(elapsed < p.DEADLINE <= p.MAX_SECONDS, "wall_budget")
    return dict(
        measured_steps=list(p.PROFILE),
        wall_seconds=elapsed,
        smoke_gpu_hours=p.WORLD * elapsed / 3600,
        median_update_seconds=median(times),
        median_max_rank_wall_seconds=median(wall),
        median_max_cuda_ms=median(cuda),
        synthetic_positions_per_second=len(times) * p.POSITIONS / sum(times),
        peak_allocated_gib=max(x["allocated_gib"] for x in measurements),
        peak_reserved_gib=max(x["reserved_gib"] for x in measurements),
        peak_board_fraction=max(x["peak_board_fraction"] for x in measurements),
        mean_gpu_busy=sum(busy) / len(busy) if len(busy) == len(times) else None,
    )


def assess(evidence, source):
    oracle.guard()
    workers = evidence["workers"]
    check(
        all(evidence[k] == v for k, v in source.items())
        and evidence["world"] == len(workers) == p.WORLD
        and evidence["backend"] == "nccl"
        and evidence["calls"] == list(p.CALLS)
        and evidence["topology"] == f.topology()
        and evidence["schedule"] == plan.receipt(plan.Schedule("confirmation", 42)),
        "changed smoke configuration",
    )
    checkpoint = evidence["checkpoint"]
    check(
        c.is_hash(checkpoint["sha256"])
        and type(checkpoint["bytes"]) is int
        and 0 < checkpoint["bytes"] <= 4 * 2**20,
        "wrong restart receipt",
    )
    device = workers[0]["device"]
    check(
        isinstance(device, str)
        and len(device) <= 96
        and "H100" in device
        and all(
            w["device"] == device and w["capability"] == [9, 0] and number(w["total_bytes"]) > 0
            for w in workers
        ),
        "expected eight matching H100s",
    )
    failures = set()

    def require(test, name):
        if not test:
            failures.add(name)

    checks = comparisons(evidence, require)
    reduction = reductions(workers, require)
    profile = timing(evidence, require)
    return dict(
        **source,
        verified=True,
        passed=not failures,
        failures=sorted(failures),
        world=p.WORLD,
        device=device,
        topology=evidence["topology"],
        coordinates=checks,
        synchronization=reduction,
        profile=profile,
        requires_review=True,
        grants_training=False,
    )


def replay(out: Path, *, expected: str, release_sha256: str):
    """Recompute order, word commitments, all pass conditions and measured aggregates."""
    source = p.source(release_sha256)
    out = Path(out).absolute()
    check(
        out.resolve() == out
        and {file.name for file in out.iterdir()} == {"complete.json", "evidence.json"},
        "unexpected scratch inventory",
    )
    receipt = p.read_pin(out / "complete.json", expected)
    check(set(receipt) == {"evidence_sha256", "summary"}, "wrong completion record")
    evidence = p.read_pin(out / "evidence.json", receipt["evidence_sha256"])
    report = assess(evidence, source)
    check(c.digest(receipt["summary"]) == c.digest(report), "changed aggregate")
    return dict(**report, complete_sha256=expected)


def publish(out, evidence, release_sha256):
    summary = assess(evidence, p.source(release_sha256, worker=True))
    pin = p.write_new(out / "evidence.json", evidence)
    complete = p.write_new(out / "complete.json", dict(evidence_sha256=pin, summary=summary))
    return replay(out, expected=complete, release_sha256=release_sha256)

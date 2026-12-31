"""Verify committed student width profiles and their separate second-update replays."""

from hashlib import sha256
from itertools import accumulate, islice
import json
import math
from pathlib import Path
from statistics import mean, median

from data import check
from evaluation.long_context import digest
from state_loop.recipe import Recipe, design
from training import audit, execution
from training.config import INVENTORY, LONG_DEV, STARTS, STEPS

WORLD = 8
TOKENS = tuple(accumulate(n * b for _, n, b in STEPS))
LOSSES = {"objective", "denoise", "answers", "router", "state_loss", "grad"}
PHASES = {"inputs", "targets", "forward", "backward", "clip", "optimizer"}
PARAMS, TRAINABLE, TEACHER = 200_693_443, 200_527_043, 199_635_840
SAMPLE = 11_523


def _file(out, name):
    path = out / name
    check(path.is_file() and not path.is_symlink(), f"missing or redirected {name}")
    return path


def _record(raw):
    def unique(items):
        result = dict(items)
        check(len(items) == len(result), "repeated field")
        return result

    record = json.loads(raw, object_pairs_hook=unique)
    check(type(record) is dict, "expected object")
    digest(record)  # reject nonfinite values even in nested fields
    return record


def _read(out, name):
    return _record(_file(out, name + ".json").read_bytes())


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _rows(out, step, recipe):
    """Read only committed profile windows, including any partial warmup."""
    rows = {stage: [] for stage, start in enumerate(STARTS) if start <= step}
    with _file(out, "training.jsonl").open("rb") as stream:
        for i, line in enumerate(islice(stream, step), 1):
            stage, width, batch = STEPS[i - 1]
            if i >= STARTS[stage] + 120:
                continue
            check(line.endswith(b"\n"), "incomplete profile measurement")
            row = _record(line)
            policy = recipe.policy if stage == 0 else None
            check(
                digest([row[k] for k in ("step", "stage", "width", "batch", "tokens", "packed")])
                == digest([i, stage, width, batch, TOKENS[i - 1], policy])
                and all(
                    _number(row[k])
                    for k in LOSSES
                    | {
                        "hours",
                        "throughput",
                        "seconds",
                        "peak_board_fraction",
                        "mean_board_fraction",
                        "board_gib",
                        "reserved_gib",
                        "allocated_gib",
                    }
                )
                and row["seconds"] > 0
                and math.isclose(row["throughput"] * row["seconds"], width * batch, rel_tol=1e-12)
                and row["hours"] > (rows[stage][-1]["hours"] if rows[stage] else 0)
                and 0 < row["mean_board_fraction"] <= row["peak_board_fraction"] < 0.99
                and 0 < row["allocated_gib"] <= row["reserved_gib"] <= row["board_gib"]
                and (
                    row["mean_gpu_busy"] is None
                    or (_number(row["mean_gpu_busy"]) and 0 <= row["mean_gpu_busy"] <= 1)
                ),
                "invalid profile measurement",
            )
            rows[stage].append(row)
    check(
        all(len(r) == min(120, step - STARTS[k] + 1) for k, r in rows.items()),
        "incomplete profile window",
    )
    return rows


def _operators(trace):
    ops = trace["operators"]
    check(set(ops) == PHASES | {"backward_grad_enabled"}, "missing execution phase")
    for entries in ops.values():
        check(entries, "empty execution phase")
        for counts in entries.values():
            rectangle = counts.get("fused_attention_rectangle_flops", 0)
            saved = counts.get("fused_causal_savings_estimate", 0)
            check(
                set(counts) <= set(execution.FIELDS)
                and counts["calls"] > 0
                and all(type(v) is int and v >= 0 for v in counts.values())
                and saved <= rectangle
                and rectangle - saved <= counts.get("matrix_flops", 0),
                "invalid operator counter",
            )
    reduced = execution.reduce_ops([dict(ops=ops)])
    check(
        digest(reduced["phases"]) == digest(trace["phases"])
        and digest(reduced["total"]) == digest(trace["total"])
        and all(trace["phases"][p]["matrix_flops"] > 0 for p in ("targets", "forward", "backward")),
        "execution totals or teacher work",
    )


def _workers(trace, width, batch):
    # Blocks zero and one exhaust their prefix on exact pages. Remaining queries
    # check two KV heads, each with 128 coordinates of background mass.
    per_rank = batch // WORLD
    mass = dict(
        coordinates=per_rank * (width // 32 - 2) * 256,
        batches=1 if batch == 32 else per_rank * width // 4096,
        eps_multiple=16,
        flagged=0,
        nonfinite=0,
        nonpositive=0,
    )
    logical = dict(
        parameters=4 * PARAMS,
        gradients=4 * TRAINABLE,
        optimizer=8 * TRAINABLE + 4 * 237,
        buffers=4 * 640 * 160,
        teacher=4 * TEACHER,
    )
    workers = trace["workers"]
    check(digest([w["rank"] for w in workers]) == digest(list(range(WORLD))), "rank coverage")
    for worker in workers:
        times = worker["instrumented_phase_seconds"]
        check(
            digest(worker["mass_audit"]) == digest(mass)
            and digest(worker["logical_bytes"]) == digest(logical)
            and set(times) == PHASES
            and all(_number(v) and v >= 0 for v in times.values())
            and all(
                type(worker[k]) is int and worker[k] > 0
                for k in (
                    "matrix_flops",
                    "process_peak_rss_bytes",
                    "allocated_peak_bytes",
                    "reserved_peak_bytes",
                )
            )
            and worker["allocated_peak_bytes"] <= worker["reserved_peak_bytes"],
            "rank memory or work mismatch",
        )
    check(
        sum(w["matrix_flops"] for w in workers) == trace["total"]["matrix_flops"],
        "rank matrix work mismatch",
    )


def _sample(out, row, proof):
    width, batch, step = row["width"], row["batch"], row["step"]
    check(
        digest(_read(out, f"replay-{width}")) == digest(proof)
        and set(proof) == {"step", "execution_sha256", "checks"}
        and type(proof["step"]) is int
        and proof["step"] == step
        and type(proof["checks"]) is list
        and len(proof["checks"]) == WORLD,
        "replay binding",
    )
    for stats in proof["checks"]:
        diffs = stats["loss_differences"]
        check(
            set(stats) == {"values", "loss_differences", "max_abs"}
            and type(stats["values"]) is int
            and stats["values"] == SAMPLE
            and set(diffs) == LOSSES
            and all(_number(x) and x >= 0 for x in (stats["max_abs"], *diffs.values()))
            # One endpoint and an unsigned delta bound the magnitude of the other.
            and all(d <= max(1e-5, 0.002 * (abs(row[k]) + d)) for k, d in diffs.items()),
            "invalid replay measurements",
        )
    raw = _file(out, f"execution-{width}.json").read_bytes()
    check(sha256(raw).hexdigest() == proof["execution_sha256"], "execution digest")
    trace = _record(raw)
    check(
        digest([trace[k] for k in ("version", "step", "width", "batch", "positions", "world")])
        == digest([execution.VERSION, step, width, batch, width * batch, WORLD])
        and _number(trace["instrumented_seconds"])
        and trace["instrumented_seconds"] > 0
        and digest(trace["replay_seconds"]) == digest(row["seconds"]),
        "wrong execution sample",
    )
    _operators(trace)
    _workers(trace, width, batch)
    return trace


def _complete(out, rows, trace, recipe):
    stage, width = rows[0]["stage"], rows[0]["width"]
    measured = rows[20:]
    busy = [r["mean_gpu_busy"] for r in measured if r["mean_gpu_busy"] is not None]
    seconds = [r["seconds"] for r in measured]
    profile = dict(
        stage=stage,
        width=width,
        warmup=20,
        measured=100,
        first=measured[0]["step"],
        last=measured[-1]["step"],
        median_seconds=median(seconds),
        median_throughput=median(r["throughput"] for r in measured),
        training_throughput=100 * trace["positions"] / sum(seconds),
        peak_board_gib=max(r["board_gib"] for r in measured),
        peak_reserved_gib=max(r["reserved_gib"] for r in measured),
        peak_board_fraction=max(r["peak_board_fraction"] for r in measured),
        mean_board_fraction=mean(r["mean_board_fraction"] for r in measured),
        mean_gpu_busy=mean(busy) if len(busy) == 100 else None,
        gpu_busy_samples=len(busy),
        trainer_hours=measured[-1]["hours"] - rows[19]["hours"],
    )
    n = trace["positions"]
    per_position = trace["total"]["matrix_flops"] / n
    throughput = profile["training_throughput"]
    tflops = per_position * throughput / 1e12
    cost = dict(
        version=execution.VERSION,
        sample_step=STARTS[stage] + 1,
        width=width,
        sampled_positions=n,
        world=WORLD,
        matrix_flops_per_position=per_position,
        unmasked_matrix_flops_per_position=per_position
        + trace["total"]["fused_causal_savings_estimate"] / n,
        estimated_global_matrix_tflops=tflops,
        estimated_per_gpu_matrix_tflops=tflops / WORLD,
        measured_positions_per_second=throughput,
        measured_peak_board_gib=profile["peak_board_gib"],
        mean_board_fraction=profile["mean_board_fraction"],
        mean_gpu_busy=profile["mean_gpu_busy"],
    )
    check(
        digest(_read(out, f"profile-{width}")) == digest(profile)
        and digest(_read(out, f"cost-profile-{width}")) == digest(cost)
        and profile["peak_board_fraction"] < 0.968,
        "unverified profile or cost",
    )
    record = dict(
        **profile,
        cost=cost,
        id=recipe.id,
        policy=recipe.policy if stage == 0 else None,
        stream=recipe.stream.get(str(width), [4096, 16]),
    )
    expected = dict(width=width, profiles=[record], preferred=recipe.id)
    check(digest(audit.profiles([out], width)) == digest(expected), "profile record disagreement")
    return digest(record)


def _verify(out, step, replays):
    check(
        type(step) is int
        and 1 <= step <= len(STEPS)
        and type(replays) is dict
        and set(replays) == {str(k) for k, first in enumerate(STARTS) if first < step},
        "wrong replay horizon",
    )
    latest, run = _read(out, "latest"), _read(out, "run")
    recipe = Recipe(**design(run["recipe"]["arm"]))
    check(
        type(latest["step"]) is int
        and latest["step"] == step
        and digest(run["recipe"]) == digest(recipe.fixed())
        and run["inventory"] == INVENTORY
        and run["long_dev"] == LONG_DEV
        and digest([run[k] for k in ("world", "seed", "params", "trainable", "teacher_params")])
        == digest([WORLD, 42, PARAMS, TRAINABLE, TEACHER]),
        "wrong student or checkpoint cursor",
    )
    result = {}
    for stage, rows in _rows(out, step, recipe).items():
        if len(rows) == 1:
            continue
        trace = _sample(out, rows[1], replays[str(stage)])
        if len(rows) == 120:
            result[str(trace["width"])] = _complete(out, rows, trace, recipe)
    check(
        digest(_read(out, "latest")) == digest(latest) and digest(_read(out, "run")) == digest(run),
        "training cursor changed",
    )
    return result


def verify(out: Path, *, step: int, replays: dict) -> dict[str, str]:
    """Audit committed widths against the supplied authenticated checkpoint prefix."""
    try:
        return _verify(out, step, replays)
    except (KeyError, IndexError, AttributeError, TypeError, OverflowError) as error:
        raise ValueError("malformed profile record") from error

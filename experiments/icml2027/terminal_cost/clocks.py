"""Verify retained optimizer and trainer clocks through an exact saved prefix."""

from hashlib import sha256
from math import fsum, isclose

import boundary_snapshot as b
from wide_clock import history
from width_checks import _parse, _number
from window_gain import require


def update(n, line, prior):
    if n <= 11394:
        return history._update(n, line, prior)
    require(
        11394 < n <= 11778 and line.endswith(b"\n"),
        "outside later stages or partial update",
    )
    stage = 3 if n <= 11650 else 4
    part = b.cost.STAGES[stage]
    row = _parse(line)
    fields = [row[k] for k in ("step", "stage", "width", "batch", "tokens")]
    require(
        all(type(x) is int for x in fields)
        and fields == [n, stage, part.width, part.batch, b.positions(n)]
        and all(
            _number(row[k])
            for k in ("seconds", "hours", "throughput", "objective", "grad")
        )
        and row["seconds"] > 0
        and row["hours"] > prior
        and isclose(
            row["seconds"] * row["throughput"], part.width * part.batch, rel_tol=1e-6
        ),
        "wrong retained update",
    )
    return row


def clock(folder, arm, bounds, points):
    """Use the full surviving training log, matching every interval, even before the requested grid."""
    require(
        folder.resolve(strict=True) == folder
        and arm in b.cost.ROLES
        and folder.name == f"iterative-v4-{arm.lower()}-s42"
        and points
        and all(type(n) is int and 10882 <= n <= 11778 for n in points)
        and list(points) == sorted(set(points)),
        "untrusted folder or clock grid",
    )
    original = b.read(history.BASE / "efficiency_v4/through-8834.json", history.FIRST)[
        "measured"
    ][arm]
    stopped = b.read(history.BASE / "restart_audit/stopped.json", history.STOPPED)[
        "reader"
    ][arm]
    path = folder / "training.jsonl"
    b.signature(path)
    global_hash, segment = sha256(), sha256()
    seconds, trainer, result = [], 0, {}
    prior = None
    with path.open("rb") as source:
        for n in range(1, max(points) + 1):
            raw = source.readline()
            row = update(n, raw, trainer)
            old, trainer = trainer, row["hours"]
            seconds.append(row["seconds"])
            global_hash.update(raw)
            if n > 8834:
                segment.update(raw)
            if n not in (8834, 9728) and n not in b.STOPS and n not in points:
                continue
            credit = fsum(seconds) / 450
            require(0 < credit <= trainer and old < trainer, "invalid device clock")
            if n == 8834:
                require(
                    original["source"] == b.SOURCE
                    and original["release"] == b.RELEASE
                    and original["positions"] == row["tokens"]
                    and original["trainer_hours"] == trainer,
                    "invalid 16K clock",
                )
                history._match(credit, original["credited_hours"])
                prior, hours = n, trainer
            elif n == 9728:
                require(
                    global_hash.hexdigest() == stopped["prefix"]
                    and trainer == stopped["recorded_trainer_h"],
                    "different interrupted prefix",
                )
                history._match(credit, stopped["retained_optimizer_h"])
            elif n in b.STOPS:
                record = bounds[arm, n]
                require(
                    record["step"] == n
                    and record["previous"] == prior
                    and history._boundary(folder, arm, record) == hours
                    and record["updates_sha256"] == segment.hexdigest(),
                    "unreconciled clock interval",
                )
                history._endpoint(
                    row,
                    record["cumulative_trainer_gpu_hours"],
                    record["development_nll"],
                )
                history._match(credit, record["cumulative_optimizer_gpu_hours"])
                history._match(fsum(seconds[prior:]), record["interval"]["seconds"])
                prior, hours, segment = n, trainer, sha256()
            if n in points:
                _, _, dev = points[n]
                history._endpoint(row, dev["hours"], dev["causal"])
                result[n] = dict(
                    credited_hours=credit,
                    trainer_hours=trainer,
                    prefix_sha256=global_hash.hexdigest(),
                )
    require(list(result) == list(points), "incomplete clock")
    history.stable(folder, max(points), global_hash.hexdigest())
    return result

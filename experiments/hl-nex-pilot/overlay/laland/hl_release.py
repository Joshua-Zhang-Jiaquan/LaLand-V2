"""Explicit non-training readiness checks and separately invoked GPU experiments."""

import argparse
import json
import math
import os
import time
from uuid import uuid4

import torch.distributed as dist

from .data import checksum
from .hl_checkpoint import gather, publish, rank, together, verify
from .hl_config import PROBE_STEPS, PROFILE_STEPS, PROFILE_WARMUP, digest, identity
from .hl_data import check_validation
from .hl_parallel import initialize
from .hl_train import launch_state, options, prepare, run_steps, scheduled_exposure


def validate_rows(rows, run, n):
    if len(rows) != n or not rows[0]["attempt"] or len({r["attempt"] for r in rows}) != 1:
        raise ValueError("Need one complete attempt")
    for i, row in enumerate(rows, 1):
        step = i + max(run["branch"], run.get("origin", 0))
        expected = (
            step - 1 if i == 2 or (i == 1 and max(run["branch"], run.get("origin", 0))) else None
        )
        if (
            row["step"] != step
            or row["restored"] != expected
            or type(row["restored"]) is not type(expected)
        ):
            raise ValueError("Missing actual restart")
        if not all(
            math.isfinite(row[k]) and row[k] > 0
            for k in (
                "seconds",
                "tokens_per_second",
                "positions",
                "active_targets",
                "ce",
                "peak_reserved",
            )
        ):
            raise ValueError("Invalid probe counters")
        if run.get("config", {}).get("size") == "pilot" and run.get("world") == 8:
            if not row["peak_reserved"] <= row.get("peak_board_estimate", 0) <= 73 * 2**30:
                raise ValueError("Missing or unsafe pilot board memory estimate")
        elif row["peak_reserved"] > 70 * 2**30:
            raise ValueError("Peak reserved memory above 70 GiB")
        if row["grad"]["L"] <= 0 or any(not math.isfinite(v) for v in row["grad"].values()):
            raise ValueError("Bad L gradient")
        if run["variant"] != "low" and (
            row["grad"]["H"] <= 0 or row["grad"]["interface"] <= 0 or row["gate"] <= 0
        ):
            raise ValueError("Inactive H path")
        if run["velocity"] and (row["teacher_positions"] <= 0 or not 0 < row["aux"] < math.inf):
            raise ValueError("Missing velocity signal")
        if not run["velocity"] and (row["teacher_positions"] or row["aux"]):
            raise ValueError("Unexpected teacher work")
        if i in (1, n) or row["validation"]:
            check_validation(row["validation"])


def verify_proof(path, run, phase, n):
    if not path:
        raise ValueError(f"Missing --{phase} directory")
    info = json.loads((path / "receipt.json").read_text())
    if (
        not 0 < info["wall_seconds"] < math.inf
        or info["phase"] != phase
        or info["source"] != identity()
    ):
        raise ValueError("Stale receipt")
    if info["log"] != checksum(path / "train.jsonl"):
        raise ValueError("Changed log")
    rows = [json.loads(x) for x in (path / "train.jsonl").read_text().splitlines()]
    validate_rows(rows, run, n)
    step = path / f"step-{max(run['branch'], run.get('origin', 0)) + n:08d}"
    state = verify(step, dict(run, phase=phase), True)
    if (
        state["step"] != max(run["branch"], run.get("origin", 0)) + n
        or digest(state) != info["pair"]
        or info["attempt"] != rows[0]["attempt"]
    ):
        raise ValueError("Wrong release snapshot")


def require(a, run):
    if run["config"]["size"] == "tiny" or run["target"].get("device") == "cpu":
        raise ValueError("No fixture promotion")
    for phase, n in (("probe", PROBE_STEPS), ("profile", PROFILE_STEPS)):
        verify_proof(getattr(a, phase), run, phase, n)


def check_experiment(a, phase):
    """Validate the requested stop without starting a run or claiming the output."""
    _, _, corpus, run = prepare(a, phase)
    if a.resume or a.out is None:
        raise ValueError("Use a fresh GPU experiment output")
    if phase == "profile":
        together(lambda: verify_proof(a.probe, run, "probe", PROBE_STEPS))
    n = PROBE_STEPS if phase == "probe" else PROFILE_STEPS
    start = max(run["branch"], run.get("origin", 0))
    # Validate the entire experiment before writing even its first snapshot.
    a.steps = start + n
    launch_state(a, run, corpus)
    return run, start, n


def experiment(a, phase):
    run, start, n = check_experiment(a, phase)
    attempt = gather(uuid4().hex)[0]
    t0 = time.perf_counter()
    a.steps = start + 1
    a.resume = run_steps(a, phase, attempt)
    a.steps = start + n
    last = run_steps(a, phase, attempt)
    wall = max(gather(time.perf_counter() - t0))
    if not rank():
        rows = [json.loads(line) for line in (a.out / "train.jsonl").read_text().splitlines()]
        validate_rows(rows, run, n)
        state = verify(last, run, True)
        measured = rows[PROFILE_WARMUP:] if phase == "profile" else rows
        publish(
            a.out / "receipt.json",
            dict(
                attempt=attempt,
                phase=phase,
                source=identity(),
                log=checksum(a.out / "train.jsonl"),
                pair=digest(state),
                wall_seconds=wall,
                measured=len(measured),
                tokens_per_second=sum(r["positions"] for r in measured)
                / sum(r["seconds"] for r in measured),
                scheduler=os.getenv("SLURM_JOB_ID", "manual"),
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="phase", required=True)
    commands.add_parser("hardware")
    for name in ("probe", "profile", "check"):
        options(commands.add_parser(name))
    a = p.parse_args()
    try:
        if a.phase == "hardware":
            device, target = initialize()
            if not rank():
                print(json.dumps(dict(source=identity(), target=target)))
        elif a.phase == "check":
            if a.fixture or a.size == "tiny":
                raise ValueError("No fixture promotion")
            _, _, data, run = prepare(a, "train")
            recovery = launch_state(a, run, data)
            together(lambda: require(a, run))
            if not rank():
                print(
                    json.dumps(
                        dict(
                            verified=True,
                            run=run,
                            out=str(a.out),
                            stop=a.steps,
                            exposure=scheduled_exposure(a, run, data, recovery),
                            restored=recovery[0]["step"] if recovery else None,
                        )
                    )
                )
        else:
            if a.dry_run:
                p.error("Use audit or hardware for non-training checks")
            experiment(a, a.phase)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""One local torchrun worker. Admission, budget reservation and dispatch are external."""

from datetime import timedelta
import fcntl
import os
import time

import torch
import torch.distributed as dist

from data import check, read
from long_training import contract as c
from long_training.worker import primary
from staged_training.worker import local_check, stopping
from training import config, store

from .gates import Stage
from .worker import Worker


def exit_record(out, charge, pin, status):
    """Keep the grant ID on the final accounting event of each attempt."""
    latest = out / "latest.json"
    step = read(latest)["step"] if latest.exists() else 0
    store.append(
        out / "cost.jsonl",
        dict(
            step=step,
            event=status,
            grant_sha256=pin,
            hours=charge.hours(),
            attempt=charge.attempt,
            epoch=time.time(),
        ),
    )


def run(paths, arm, grant, pin, data, teacher):
    rank = int(os.environ["LOCAL_RANK"])
    check(
        int(os.environ["WORLD_SIZE"])
        == int(os.environ["LOCAL_WORLD_SIZE"])
        == torch.cuda.device_count()
        == c.WORLD
        and 0 <= rank == int(os.environ["RANK"]) < c.WORLD,
        "one eight-rank node required",
    )
    torch.cuda.set_device(rank)
    check(
        "H100" in torch.cuda.get_device_name(rank) and torch.cuda.is_bf16_supported(),
        "H100 BF16 required",
    )
    torch.cuda.set_per_process_memory_fraction(0.947, rank)
    check(config.archive_digest() == arm.release, "unapproved training archive")
    paths.protect(data)
    out = paths.home(Stage(grant["width"]).index)
    if teacher is not None:
        check(
            not teacher.is_relative_to(data) and not teacher.is_relative_to(out),
            "unexpected teacher location",
        )
    check(bool(arm.recipe.teacher_sha256) == (teacher is not None), "teacher identity")
    out.mkdir(exist_ok=True, parents=True)
    dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    try:
        lock = None

        def acquire():
            nonlocal lock
            lock = (out / ".trainer.lock").open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            check(not stopping(out), "operation already paused")

        primary(acquire)
        charge = local_check(lambda: store.Charge(out, c.WORLD) if not rank else None)
        event = "failed"
        try:
            worker = Worker(
                arm, paths, grant, pin, data, teacher, torch.device("cuda", rank), charge
            )
            status = worker.execute()
            check(status != "paused before next update", "no new checkpoint")
            dist.barrier()
            primary(lambda: store.mark(out, status))
            event = "exit"
        finally:
            if rank == 0 and getattr(charge, "admitted", False):
                exit_record(out, charge, pin, event)
    finally:
        dist.destroy_process_group()

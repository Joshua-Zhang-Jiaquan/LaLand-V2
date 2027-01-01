"""NCCL rank of the single, externally reviewed synthetic arithmetic check."""

import argparse
from datetime import timedelta
import os
from pathlib import Path

from . import entry


def rank_identity(environ):
    entry.require(
        environ.get("WORLD_SIZE") == environ.get("LOCAL_WORLD_SIZE") == "8"
        and environ.get("RANK")
        == environ.get("LOCAL_RANK")
        in {str(i) for i in range(8)}
        and environ.get("GROUP_RANK") == "0"
        and environ.get("TORCHELASTIC_RESTART_COUNT") == "0"
        and environ.get("TORCHELASTIC_MAX_RESTARTS") == "0",
        "one fresh local eight-device process group required",
    )
    return int(environ["LOCAL_RANK"])


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("work", type=Path)
    p.add_argument("pilot", type=Path)
    p.add_argument("ticket")
    args = p.parse_args()
    rank = rank_identity(os.environ)
    source = Path(__file__).resolve().parents[3]
    entry.preflight(args.work, args.pilot, args.ticket, source, initial=False)
    entry.arm_rank(entry.running(args.work, args.ticket), entry.spec()["minutes"])
    import torch
    from torch import distributed as dist
    from generated_step.rows import Generated, FIRST
    from .machine import qualified, leader_write
    from .trajectory import run
    from .verify_result import validate

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    entry.require(
        [Generated(i).digest() for i in (FIRST, FIRST + 1)] == entry.DATA,
        "unexpected row bytes",
    )
    entry.require(torch.cuda.device_count() == 8, "wrong local card count")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(rank)
    qualified(device, torch.cuda)
    torch.cuda.set_per_process_memory_fraction(0.947, rank)
    torch.cuda.manual_seed(42)
    dist.init_process_group("nccl", timeout=timedelta(seconds=420), device_id=device)
    try:
        index = 0

        def record_event(item):
            nonlocal index
            entry.require(rank == 0 and index < 6, "invalid progress channel")
            index += 1
            entry.record(
                args.work / f"event-{index}.json", dict(manifest=args.ticket, **item)
            )
            entry.live(args.pilot)

        report = run(device, emit=record_event)

        def finish():
            entry.require(index == 6, "incomplete instrumentation")
            entry.record(args.work / "report.json", report)
            summary = validate(report)
            entry.record(args.work / "summary.json", summary)
            print(
                "D2 numerical agreement",
                summary["passed"],
                "byte equality",
                summary["exact"],
                flush=True,
            )
        leader_write(dist, finish)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

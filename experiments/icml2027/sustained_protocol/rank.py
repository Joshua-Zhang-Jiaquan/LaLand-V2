"""Run one fresh eight-rank group, only after separate release admission."""

import argparse
from datetime import timedelta
import os
from pathlib import Path

from generated_device.bundle import _blob
from generated_device.rank import rank_identity
from . import entry, validate
from .bundle import basis


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("work", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("ticket")
    a = parser.parse_args()
    rank = rank_identity(os.environ)
    source = Path(__file__).resolve().parents[3]
    meta = entry.preflight(a.work, a.pilot, a.ticket, source, initial=False)
    entry.base.arm_rank(entry.running(a.work, a.ticket), entry.spec()["minutes"])
    review, digest = _blob(a.work / "review.json")
    entry.require(digest == meta["review"], "changed review")
    prior = basis(entry.arithmetic_for(a.pilot), review, meta)
    import torch
    from torch import distributed as dist
    from generated_device.machine import qualified, leader_write
    from sustained_step import run

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    entry.require(torch.cuda.device_count() == 8, "expected one eight-card group")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(rank)
    qualified(device, torch.cuda)
    torch.cuda.set_per_process_memory_fraction(0.947, rank)
    torch.cuda.manual_seed(42)
    dist.init_process_group("nccl", timeout=timedelta(seconds=420), device_id=device)
    try:
        count = 0

        def emit(item):
            nonlocal count
            count += 1
            entry.require(
                rank == 0 and count == item["count"] <= entry.STEPS
                and item["step"] == count + 10882
                and item["event"] in ("update", "memory-limit"),
                "unexpected generated observation",
            )
            entry.record(a.work / f"event-{count:03d}.json", dict(manifest=a.ticket, **item))
            entry.live(a.pilot)

        entry.live(a.pilot)
        report = run(device, emit, arithmetic=prior)

        def finish():
            entry.require(count == entry.STEPS, "incomplete observations")
            entry.record(a.work / "report.json", report)
            summary = validate(report, prior)
            entry.record(a.work / "summary.json", summary)
            print("D2 generated-only throughput, feasible for interpretation",
                  summary["usable_for_feasibility"], flush=True)
        leader_write(dist, finish)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

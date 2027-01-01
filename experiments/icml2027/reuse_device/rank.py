"""One local encoder or decoder comparison after immutable release preflight."""
from argparse import ArgumentParser
import os
from pathlib import Path
from time import time_ns

from generated_device.bundle import _blob
from generated_device.rank import rank_identity
from stable_device import settings
from unit_device.rank import identity
from . import entry
from .entry import require, canonical


def main():
    os.umask(0o077)
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("work", type=Path)
    p.add_argument("pilot", type=Path)
    p.add_argument("ticket")
    a = p.parse_args()
    rank = rank_identity(os.environ)
    source = Path(__file__).resolve().parents[3]
    meta = entry.preflight(a.work, a.pilot, a.ticket, source, initial=False)
    start = entry.base.running(a.work, a.ticket)
    spec = entry.spec()
    entry.arm_rank(start, spec["minutes"])
    review, key = _blob(a.work / "review.json")
    require(key == meta["review"] and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == spec["workspace"],
            "unverified review or environment")
    # Parent has replayed the timing chain under its lock. Ranks recheck the
    # pinned software and accelerator contract without rerunning the bootstrap.
    prior, h = _blob(entry.prior_for(a.pilot)/"report.json")
    require(h == review["prior"]["report"], "changed prerequisite")
    branch = spec["branches"][rank]

    import torch
    from .bundle import hardware, validate_result

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    settings.activate(torch)
    require(torch.cuda.device_count() == 8, "one group of eight devices required")
    torch.cuda.set_device(rank)
    d = torch.device("cuda", rank)
    torch.cuda.set_per_process_memory_fraction(0.947, rank)
    torch.cuda.manual_seed(42)
    device = identity(torch, d, a.ticket)
    hardware(device, prior)
    if branch == "encoder":
        from encoder_unit import measure
    else:
        require(branch == "refresh", "unregistered branch")
        from refresh_unit import measure
    entry.live(a.pilot)
    begin = time_ns()
    result = measure(d, rank)
    torch.cuda.synchronize(d)
    end = time_ns()
    require(canonical(identity(torch, d, a.ticket)) == canonical(device), "changed worker state")
    validate_result(result, branch, device["capacity"])
    require(result["rank"] == rank, "rank disagreement")
    entry.live(a.pilot)
    require(entry.base.running(a.work, a.ticket) == start, "changed launch")
    entry.record(a.work / f"unit-{rank}.json",
                 dict(rank=rank, branch=branch, manifest=a.ticket, hardware=device,
                      start_ns=begin, end_ns=end, result=result))


if __name__ == "__main__":
    main()

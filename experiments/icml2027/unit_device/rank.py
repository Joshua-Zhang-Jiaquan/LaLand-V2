"""One independent local process on a single full H100. No collectives or data access."""
from argparse import ArgumentParser
from hashlib import sha256
from math import isclose
import os
from pathlib import Path
from time import time_ns

from generated_device.bundle import _blob
from generated_device.machine import qualified
from generated_device.rank import rank_identity
from stable_device import settings
from . import entry
from .entry import require, canonical


def identity(torch, device, ticket):
    cuda = torch.cuda
    require(cuda.current_stream(device) == cuda.default_stream(device)
            and cuda.current_device() == device.index and torch.get_num_threads() == 1
            and not torch.distributed.is_initialized(), "shared or changed execution context")
    qualified(device, cuda)
    props = cuda.get_device_properties(device)
    uid = str(props.uuid)
    require(uid and uid != "None" and isclose(cuda.get_per_process_memory_fraction(device),
                                              0.947, rel_tol=0, abs_tol=1e-7),
            "unidentified device or changed memory cap")
    return dict(device=sha256(canonical([ticket, uid])).hexdigest(), model=cuda.get_device_name(device),
                capacity=props.total_memory, torch=str(torch.__version__), flags=settings.flags(torch))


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
    entry.base.arm_rank(start, spec["minutes"])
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
    if branch == "decoder":
        from decoder_unit import run
    else:
        from vocab_unit import run
    entry.live(a.pilot)
    begin = time_ns()
    result = run(d)
    torch.cuda.synchronize(d)
    end = time_ns()
    require(canonical(identity(torch, d, a.ticket)) == canonical(device), "changed worker state")
    validate_result(result, branch, device["capacity"])
    entry.live(a.pilot)
    require(entry.base.running(a.work, a.ticket) == start, "changed launch")
    entry.record(a.work / f"unit-{rank}.json",
                 dict(rank=rank, branch=branch, manifest=a.ticket, hardware=device,
                      start_ns=begin, end_ns=end, result=result))


if __name__ == "__main__":
    main()

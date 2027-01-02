"""Rank entry for D2 clock reuse, with the strict control arithmetic."""
import argparse
from datetime import timedelta
from hashlib import sha256
import os
from pathlib import Path

from generated_device.bundle import _blob
from generated_device.rank import rank_identity
from stable_device import checks, settings
from stable_device.rank import _probes
from . import bundle, entry
from .entry import canonical, require


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("work", type=Path)
    p.add_argument("pilot", type=Path)
    p.add_argument("ticket")
    a = p.parse_args()
    rank = rank_identity(os.environ)
    source = Path(__file__).resolve().parents[3]
    rate = entry.choice(a.work, a.pilot)
    meta = entry.preflight(a.work, a.pilot, a.ticket, source, initial=False)
    entry.base.arm_rank(entry.running(a.work, a.ticket), entry.spec(rate)["minutes"])
    review, h = _blob(a.work / "review.json")
    require(h == meta["review"] and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == entry.WORKSPACE,
            "unverified review or environment")
    # The launcher verified the complete chain under its exclusive lock.
    # Recheck the immutable report used here, without launching eight bootstraps.
    earlier, report_pin = _blob(entry.prior_for(a.pilot, rate) / "report.json")
    require(report_pin == review["prior"]["report"], "wrong prerequisite report")
    if rate:
        prior_summary = checks.validate(earlier)
        bundle.passing(prior_summary)
    else:
        require(report_pin == entry.PRIOR_TIMING and len(earlier["updates"]) == 120,
                "wrong combined timing")

    import torch
    from torch import distributed as dist

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    settings.activate(torch)
    require(torch.cuda.device_count() == 8, "expected one eight-device group")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(rank)
    from generated_device.machine import qualified, leader_write
    from generated_step.rows import Generated, FIRST
    from training import train

    require([Generated(i).digest() for i in (FIRST, FIRST + 1)] == entry.base.DATA,
            "changed arithmetic data")
    qualified(device, torch.cuda)
    torch.cuda.set_per_process_memory_fraction(0.947, rank)
    torch.cuda.manual_seed(42)
    dist.init_process_group("nccl", timeout=timedelta(seconds=420), device_id=device)
    try:
        policy = train.consensus(settings.flags(torch))
        prior_policy = earlier["stability"]["settings"] if rate else earlier["stability"]
        require(canonical(policy) == canonical(prior_policy)
                and str(torch.__version__) == earlier["torch"], "different prior kernel policy")
        count = 0

        def emit(item):
            nonlocal count
            count += 1
            require(rank == 0 and canonical(settings.flags(torch)) == canonical(policy),
                    "changed numerical policy")
            if rate:
                require(count == item["count"] <= 120 and item["step"] == 10882 + count
                        and item["event"] in ("update", "memory-limit"), "unexpected timing event")
                name = f"event-{count:03d}.json"
            else:
                require(count <= 6, "extra diagnostic event")
                name = f"event-{count}.json"
            entry.record(a.work / name, dict(manifest=a.ticket, **item))
            entry.live(a.pilot)

        entry.live(a.pilot)
        if rate:
            from clock_updates import run
            reference, _ = checks.separate(earlier)
            result = run(device, emit, arithmetic=reference)
            result["stability"] = policy
        else:
            state = torch.random.get_rng_state().clone(), torch.cuda.get_rng_state(device).clone()
            pre = _probes(device, train, dist, leader_write)
            require(train.consensus(settings.flags(torch)) == policy
                    and torch.equal(state[0], torch.random.get_rng_state())
                    and torch.equal(state[1], torch.cuda.get_rng_state(device)),
                    "probes mutated training defaults or RNG state")
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            dist.barrier()
            from clock_updates import witnessed
            result, parts = witnessed(device, emit)
            result["stability"] = dict(settings=policy, preflight=pre, witnesses=parts)

        require(train.consensus(settings.flags(torch)) == policy, "changed final settings")
        train.consensus(sha256(canonical(result["stability"])).hexdigest())

        def finish():
            require(count == (120 if rate else 6), "incomplete observation sequence")
            entry.record(a.work / "report.json", result)
            summary = (checks.validate_timing(result, earlier) if rate else checks.validate(result))
            entry.record(a.work / "summary.json", summary)
            print("clock D2", summary.get("passed", summary.get("usable_for_feasibility")),
                  flush=True)

        leader_write(dist, finish)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

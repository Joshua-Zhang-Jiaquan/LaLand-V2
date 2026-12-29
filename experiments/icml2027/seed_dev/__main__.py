"""One eight-H100 worker, restricted to the S24 training-side 16K development endpoint."""

from datetime import timedelta
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from data import check
from evaluation.long_context import digest
from . import aggregate, protocol, replay, verify


def execute(args, rank):
    start = time.perf_counter()
    side_pin, original = protocol.inputs(args)
    hw = dict(
        device=torch.cuda.get_device_name(rank),
        world=protocol.WORLD,
        precision="bf16",
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
    )
    identity = verify.identity(args)
    frozen = protocol.frozen
    registration = digest([side_pin, hw, identity])
    check(
        all(pin == registration for pin in frozen._gather(registration)),
        "worker identity disagreement",
    )
    if rank == 0:
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    dist.barrier()
    model = protocol.load(args, rank, side_pin)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        shard = replay.evaluate(model, args.data, rank, original)
    torch.cuda.synchronize(rank)
    parts = [None] * protocol.WORLD if rank == 0 else None
    dist.gather_object(shard, object_gather_list=parts, dst=0)
    if rank == 0:
        results = aggregate.summarize(original, parts)
        check(identity == verify.identity(args), "observer changed during replay")
        stamp = verify.publish(args, results, hw, time.perf_counter() - start)
        print(json.dumps(dict(complete_sha256=stamp)), flush=True)
    dist.barrier()


def main(argv=None):
    cli = verify.parser(__doc__)
    for key in ("data", "checkpoint", "report"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args(argv)
    os.umask(0o077)
    rank = int(os.environ["LOCAL_RANK"])
    check(
        rank == int(os.environ["RANK"])
        and 0 <= rank < protocol.WORLD
        and int(os.environ["WORLD_SIZE"])
        == int(os.environ["LOCAL_WORLD_SIZE"])
        == torch.cuda.device_count()
        == protocol.WORLD,
        "expected a single eight-GPU node",
    )
    torch.cuda.set_device(rank)
    check(
        "H100" in torch.cuda.get_device_name(rank) and torch.cuda.is_bf16_supported(),
        "H100 BF16 required",
    )
    dist.init_process_group("gloo", timeout=timedelta(minutes=90))
    try:
        execute(args, rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

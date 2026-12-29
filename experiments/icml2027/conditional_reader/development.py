"""Read-only paired 16K development worker for the pinned step-512 lexical model."""

import argparse
from datetime import timedelta
import os
from pathlib import Path

import torch
import torch.distributed as dist

from data import check, read
from evaluation import lexical as audit, score_checkpoint as frozen
from . import VERSION, panel, receipts, report


def execute(args, rank, world):
    code = receipts.sources()
    check(all(x == code for x in frozen._gather(code)), "worker source disagreement")
    receipts.verify_sidecar(read(args.checkpoint.with_suffix(".json")))
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        check(not any(args.out.iterdir()), "use an empty output directory")
        with (args.out / "running").open("x") as stream:
            stream.write(VERSION + "\n")
    dist.barrier()
    device = torch.device("cuda", rank)
    model, ident = frozen.load(args.checkpoint, args.data, device, rank)
    check(ident == receipts.EXPECTED and audit._method(model) == "lexical", "unexpected checkpoint")
    if rank == 0:
        print("conditional development", ident["arm"], ident["sha256"], flush=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        part = panel.shard(model, args.data, rank, world)
    torch.cuda.synchronize(device)
    pieces = frozen._gather(part)
    check(receipts.sources() == code, "changed source during paired scoring")
    if rank == 0:
        private = report.ordered(pieces)
        worker = dict(
            world=world,
            precision="bf16",
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            device="H100",
        )
        digest = receipts.publish(args.out, ident, private, worker, code)
        print("complete.json sha256", digest, flush=True)
    dist.barrier()


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("checkpoint", "data", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    os.umask(0o077)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    check(
        1 <= world <= min(8, torch.cuda.device_count()) and rank == int(os.environ["RANK"]),
        "single-node one through eight H100 evaluation ranks required",
    )
    torch.cuda.set_device(rank)
    check(
        "H100" in torch.cuda.get_device_name(rank) and torch.cuda.is_bf16_supported(), "H100 BF16"
    )
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    try:
        execute(args, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

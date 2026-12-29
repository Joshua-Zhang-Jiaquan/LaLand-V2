"""Read-only post hoc intervention on three development checkpoints. No training."""

import argparse
from datetime import timedelta
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from data import check, read
from evaluation import lexical as audit, score_checkpoint as frozen
from training.config import identity
from . import FrozenReader
from . import panel, report, receipts


def execute(args, rank, world):
    check(identity("research") == receipts.TRAINER, "run against the immutable a721636 modules")
    code = receipts.sources()
    check(all(x == code for x in frozen._gather(code)), "inconsistent frozen sources")
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        check(not any(args.out.iterdir()), "use a new destination")
        with (args.out / "running").open("x") as stream:
            stream.write(report.VERSION + "\n")
    dist.barrier()
    device = torch.device("cuda", rank)
    reader = FrozenReader().to(device)
    entries = []
    seen = set()
    for i, path in enumerate(args.checkpoint):
        began = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        model, ident = frozen.load(path, args.data, device, rank)
        recipe = read(path.with_suffix(".json"))["recipe"]
        ident = receipts.checkpoint(ident, audit._method(model), recipe)
        check(
            ident["arm"] not in seen and all(x == ident for x in frozen._gather(ident)),
            "repeated or inconsistent checkpoint",
        )
        seen.add(ident["arm"])
        if rank == 0:
            print("frozen content measurement", i, ident["arm"], ident["sha256"], flush=True)
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
        ):
            part = panel.shard(model, reader, args.data, rank, world)
        torch.cuda.synchronize(device)
        parts = frozen._gather(
            dict(
                rows=part,
                seconds=time.perf_counter() - began,
                gib=torch.cuda.max_memory_reserved(device) / 2**30,
            )
        )
        if rank == 0:
            worker = dict(
                world=world,
                precision="bf16",
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                peak_reserved_gib=max(x["gib"] for x in parts),
                worker_seconds=max(x["seconds"] for x in parts),
            )
            private = report.ordered([x["rows"] for x in parts])
            entries.append(receipts.publish(args.out / f"{i:03d}", ident, private, worker, code))
            print("verified aggregate", entries[-1]["aggregate"], flush=True)
            del private
        del model, part, parts
        torch.cuda.empty_cache()
        dist.barrier()
    check(
        receipts.sources() == code and identity("research") == receipts.TRAINER,
        "source changed during evaluation",
    )
    if rank == 0:
        print("complete.json sha256", receipts.seal(args.out, entries, code), flush=True)
    dist.barrier()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, nargs="+", action="extend", required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check(1 <= len(args.checkpoint) <= 3, "require one to three distinct frozen anchors")
    os.umask(0o077)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    check(
        world == torch.cuda.device_count() == 8 and rank == int(os.environ["RANK"]),
        "requires a single eight-H100 worker",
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

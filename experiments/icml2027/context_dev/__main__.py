"""One eight-H100 development worker. Use the exact source matching each training receipt."""

import argparse
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from data import read, check
from evaluation import score_checkpoint as frozen
from evaluation.long_context import digest, is_hash
from . import archive, score


def inputs(paths, pins, extrapolate):
    check(paths and (not extrapolate or len(paths) == 1), "R=8 requires one checkpoint")
    check(pins is None or len(pins) == len(paths), "unmatched SHA list")
    records = []
    for i, path in enumerate(paths):
        check(path.suffix == ".pt" and path.is_file(), "expected a training checkpoint")
        side = read(path.with_suffix(".json"))
        recipe = side.get("recipe", {})
        check(
            recipe.get("model") in ("research", "controls")
            and side.get("split", "development") == "development"
            and is_hash(side["sha256"])
            and (pins is None or pins[i] == side["sha256"]),
            "wrong checkpoint, model or phase",
        )
        if extrapolate:
            cfg = side["config"]
            check(
                recipe["model"] == "research"
                and cfg.get("tied") is True
                and cfg.get("refinement") in ("deterministic", "diffusion")
                and cfg.get("rounds") in (1, 2, 4),
                "incompatible R=8 checkpoint",
            )
        records.append(side)
    check(len({r["sha256"] for r in records}) == len(records), "duplicate checkpoint")
    return records


def execute(args, rank):
    start = time.perf_counter()
    hw = dict(
        device=torch.cuda.get_device_name(rank),
        precision="bf16",
        world=8,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
    )
    registered = inputs(args.checkpoint, args.sha256, args.extrapolate)
    pin = digest(
        dict(
            checkpoints=registered,
            hardware=hw,
            extrapolate=args.extrapolate,
            observer=score.source_id(),
        )
    )
    check(all(item == pin for item in frozen._gather(pin)), "rank disagreement")
    if rank == 0:
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    dist.barrier()
    files = {}
    records = []
    for i, (path, side) in enumerate(zip(args.checkpoint, registered, strict=True)):
        model, ident = frozen.load(path, args.data, torch.device("cuda", rank), rank)
        check(read(path.with_suffix(".json")) == side, "receipt changed after pin")
        identity = archive.receipt(side, ident)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            shard = score.evaluate(
                model,
                args.data,
                rank,
                8,
                checkpoint=identity["sha256"],
                extrapolate=args.extrapolate,
            )
        torch.cuda.synchronize(rank)
        parts = [None] * 8 if rank == 0 else None
        dist.gather_object(shard, object_gather_list=parts, dst=0)
        if rank == 0:
            entry = dict(checkpoint=identity, hardware=hw, parts=parts)
            records.append(entry)
            name = archive._filename(i)
            files[name] = archive.save(args.out / name, entry)
        del model, shard, parts
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()
    if rank == 0:
        result = archive.finish(args.out, records, files, time.perf_counter() - start)
        print(json.dumps(dict(complete_sha256=result, checkpoints=len(records))), flush=True)
    dist.barrier()


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--checkpoint", nargs="+", action="extend", type=Path, required=True)
    cli.add_argument("--sha256", nargs="+", action="extend")
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--extrapolate", action="store_true")
    args = cli.parse_args(argv)
    os.umask(0o077)
    rank = int(os.environ["LOCAL_RANK"])
    check(
        rank == int(os.environ["RANK"])
        and 0 <= rank < 8
        and int(os.environ["WORLD_SIZE"]) == torch.cuda.device_count() == 8
        and int(os.environ.get("LOCAL_WORLD_SIZE", "8")) == 8,
        "require one eight-card node",
    )
    torch.cuda.set_device(rank)
    check(
        "H100" in torch.cuda.get_device_name(rank) and torch.cuda.is_bf16_supported(),
        "need H100 BF16",
    )
    dist.init_process_group("gloo", timeout=timedelta(minutes=90))
    try:
        execute(args, rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

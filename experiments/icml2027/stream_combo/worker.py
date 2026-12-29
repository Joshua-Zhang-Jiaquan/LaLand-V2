"""Generated Gloo run with no corpus, checkpoint input, or scheduler code path."""

from argparse import ArgumentParser
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from . import guard, study
from .guard import need


def source():
    paths = set()
    for mod in tuple(sys.modules.values()):
        name = getattr(mod, "__file__", None)
        if not name or type(name) is not str:
            continue
        path = Path(name)
        if path.is_absolute() and path.is_relative_to(guard.EXPERIMENTS):
            paths.add(path.relative_to(guard.EXPERIMENTS).as_posix())
    return guard.sources(paths)


def identity():
    prev = guard.prior()
    need(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not torch.cuda.is_initialized()
        and torch.get_num_threads() == 1
        and prev["torch"] == str(torch.__version__)
        and __debug__,
        "single-thread CPU runtime and matching PyTorch required",
    )
    return dict(
        device="cpu",
        synthetic=True,
        hardware_qualified=False,
        protocol="stream-composition-v1",
        backend="gloo",
        autocast="bfloat16",
        world_size=2,
        torch=prev["torch"],
        previous=guard.REFERENCE,
        design=guard.DESIGN,
        sources=source(),
    )


def rank_main(rank, root, expected):
    torch.set_num_threads(1)
    need(guard.digest(identity()) == expected, "different rank source")
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=(root / "group").as_uri(),
        timeout=timedelta(minutes=10),
    )
    try:
        cases = [study.matrix(x) for x in guard.prior()["checks"]]
        need(guard.digest(identity()) == expected, "source changed during run")
        study.train.consensus(cases)
        if rank == 0:
            (root / "result.json").write_text(json.dumps(cases, allow_nan=False))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    os.umask(0o077)
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--identity", action="store_true")
    cli.add_argument("--expected")
    cli.add_argument("--out", type=Path)
    opt = cli.parse_args()
    info = identity()
    if opt.identity:
        print(guard.digest(info))
        return
    out = opt.out
    need(
        opt.expected == guard.digest(info)
        and not dist.is_initialized()
        and out is not None
        and out.resolve() == out
        and not out.exists()
        and not out.is_symlink()
        and out.parent.is_dir()
        and not out.is_relative_to(guard.EXPERIMENTS.parent),
        "expected identity and new absolute output outside the repository",
    )
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    with TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        mp.start_processes(rank_main, args=(root, opt.expected), nprocs=2, start_method="spawn")
        rows = json.loads((root / "result.json").read_text())
    need(info == identity(), "different final identity")
    with out.open("x") as file:
        print(
            json.dumps(dict(source=info, cases=rows), indent=2, sort_keys=True, allow_nan=False),
            file=file,
        )
    print("aggregate", guard.sha(out))


if __name__ == "__main__":
    main()

"""Two local CPU ranks with accumulation. No scheduler, private inputs or persistent checkpoints."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from training.train import optimizer
from . import replay as r
from .candidate import require

WORLD = 2


def agree(tensors):
    """Compare the named bytes across ranks after accumulation and again after update."""
    dig = hashlib.sha256()
    for key, value in sorted(tensors.items()):
        dig.update(len(key.encode()).to_bytes(8, "little"))
        dig.update(key.encode())
        if value is None:
            dig.update(b"missing")
        else:
            dig.update(json.dumps([str(value.dtype), list(value.shape)]).encode())
            dig.update(value.detach().flatten().contiguous().view(torch.uint8).numpy().tobytes())
    data = torch.tensor(list(dig.digest()), dtype=torch.uint8)
    out = [torch.empty_like(data) for _ in range(WORLD)]
    dist.all_gather(out, data)
    return torch.equal(*out)


def micro(net, inputs, enabled, sync):
    model = net.module
    with nullcontext() if sync else net.no_sync():
        with model.one_row() if enabled else nullcontext() as stats:
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                outputs = net(*inputs, segment=r.SEGMENT, group=r.GROUP)
                z = (
                    outputs[0].sum() / r.LENGTH
                    + 0.05 * outputs[1].mean()
                    + 0.01 * outputs[-1].mean()
                )
            z.backward()
    if enabled:
        require(
            stats.casts == 1 and stats.replay > 0 and stats.backward == 1, "missing recomputation"
        )
    return outputs


def exercise(case, rank):
    torch.manual_seed(30214 + rank)
    base, trial = r.pair(case)
    opts = [optimizer(m, False) for m in (base, trial)]
    first, second = (
        DDP(m, bucket_cap_mb=64, gradient_as_bucket_view=True, broadcast_buffers=False)
        for m in (base, trial)
    )
    r.exact(base.state_dict(), trial.state_dict(), "initial parameters")
    require(agree(base.state_dict()), "DDP initialization disagreement")
    for step in range(2):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        for sync in (False, True):
            # Each rank contributes different rows. Exchange which rank receives the empty cuts.
            inputs = r.sample(base.cfg, 412 + rank * 100 + step * 2 + int(sync), bool(rank) ^ sync)
            a = micro(first, inputs, False, sync)
            b = micro(second, inputs, True, sync)
            r.exact(a, b, "DDP output")
            r.exact(r.gradients(base), r.gradients(trial), "DDP gradients")
            require(agree(r.gradients(trial)) == sync, "unexpected rank synchronization")
        r.exact(
            *[
                torch.nn.utils.clip_grad_norm_(n.parameters(), 1.0, error_if_nonfinite=True)
                for n in (first, second)
            ],
            "clipping",
        )
        r.exact(r.gradients(base), r.gradients(trial), "clipped DDP gradients")
        for opt in opts:
            opt.step()
        r.exact(base.state_dict(), trial.state_dict(), "DDP parameters")
        r.exact(r.adam(base, opts[0], step + 1), r.adam(trial, opts[1], step + 1), "DDP AdamW")
        require(agree(trial.state_dict()), "post-update disagreement")
    return dict(
        architecture=case,
        updates=2,
        per_rank_rows=4,
        distinct_before_sync=True,
        equal_after_sync=True,
        bitwise_match=True,
    )


def rank_main(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(root / "group").as_uri(),
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(minutes=4),
    )
    try:
        results = [exercise(kind, rank) for kind in r.CASES]
        dist.barrier()
        if rank == 0:
            (root / "result").write_text(json.dumps(results, sort_keys=True))
    finally:
        dist.destroy_process_group()


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and torch.get_num_threads() == 1
        and not torch.cuda.is_initialized()
        and not dist.is_initialized(),
        "local CPU only",
    )
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    with TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        mp.start_processes(rank_main, args=(root,), nprocs=WORLD, start_method="spawn")
        result = dict(
            world_size=WORLD,
            device="cpu",
            backend="gloo",
            torch=str(torch.__version__),
            local_only=True,
            synthetic=True,
            hardware_qualified=False,
            checks=json.loads((root / "result").read_bytes()),
        )
    with args.out.open("x") as f:
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()

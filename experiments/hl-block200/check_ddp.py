"""Verify summed global-label weighting with uneven rank targets and accumulation."""

import tempfile
from pathlib import Path
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import torch.multiprocessing as mp
from contextlib import nullcontext
from model import LaLaLanD, corruption, tiny
from train import split_loss


def run(rank, store):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=store)
    torch.manual_seed(875)
    model = LaLaLanD(tiny(True))
    net = DDP(model)
    ids = torch.randint(0, 96, (4, 288))
    for parallel in [True, False]:
        model.zero_grad(set_to_none=True)
        for j in range(rank, 4, 2) if parallel else range(4):
            x = ids[j : j + 1]
            a = torch.zeros_like(x, dtype=torch.bool)
            if j == 0:
                a[:, -32:-28] = True
            with net.no_sync() if parallel and j < 2 else nullcontext():
                result = (net if parallel else model)(
                    x, *corruption(x, a, 42 + j), segment=64, group=2
                )
                loss = split_loss(result, 4, j == 0, 4)
                (loss * (2 if parallel else 1)).backward()
        if parallel:
            grads = [p.grad.clone() for p in model.parameters()]
        else:
            for p, g in zip(model.parameters(), grads, strict=True):
                torch.testing.assert_close(p.grad, g, atol=1e-6, rtol=1e-4)
    dist.destroy_process_group()


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        mp.start_processes(
            run, args=((Path(tmp) / "init").as_uri(),), nprocs=2, start_method="fork"
        )
    print("DDP gradients match serial accumulation")

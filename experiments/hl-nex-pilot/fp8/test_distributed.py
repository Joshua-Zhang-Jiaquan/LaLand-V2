"""Two CPU workers with different sequence lengths and checkpoint recomputation."""

from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from laland.hl_config import recipe
from laland.hl_model import Pair
from laland.hl_objective import Objective, group_parameters
from laland.hl_parallel import wrap
from laland.hl_train import update
from precision import fp8_training


def worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=Path(path).resolve().as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        torch.manual_seed(42)
        c = recipe("tiny")
        c.update(defer_sync=True, activation_gib=0, ce_chunk=8)
        pair = Pair(c, "iterative", True)
        device = torch.device("cpu")
        opt = torch.optim.AdamW(group_parameters(pair), lr=0)
        model = wrap(Objective(pair), device, False)
        run = dict(
            config=c,
            variant="iterative",
            layout=dict(accumulation=1, sharded=False),
            horizon=3815,
            branch=954,
            seed=42,
        )
        parts = [
            dict(
                acc=0,
                ids=list(range(n)),
                active=[False] + [True] * (n - 1),
                source="en_cc",
                offset=0,
                document=f"{rank}.{i}",
            )
            for i, n in enumerate(((7, 10, 17, 3), (4, 5, 9, 13))[rank])
        ]
        with fp8_training(pair, reference=True, min_rows=1) as stats:
            for step in (1251, 1252):
                update(pair, model, opt, None, None, device, run, parts, step)
            assert stats["backward"] > 0
        for values in (
            [p.detach() for p in pair.parameters()],
            [p.grad for p in pair.parameters() if p.grad is not None],
        ):
            flat = torch.cat([p.reshape(-1) for p in values])
            expected = flat.clone()
            dist.broadcast(expected, 0)
            torch.testing.assert_close(flat, expected, atol=1e-7, rtol=1e-6)
    finally:
        dist.destroy_process_group()


def test_ddp(tmp_path):
    mp.spawn(worker, (str(tmp_path / "rdv"),), nprocs=2)

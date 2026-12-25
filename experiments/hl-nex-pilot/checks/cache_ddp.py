import tempfile
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from laland.hl_config import recipe
from laland.hl_model import Pair
from laland.hl_objective import Objective, group_parameters
from laland.hl_parallel import wrap
from laland.hl_train import update


def worker(rank, path):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    dist.init_process_group(
        "gloo", init_method="file://" + path, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        for variant in ("low", "iterative"):
            parts = []
            for i, n in enumerate(((7, 10, 17, 3), (4, 5, 9, 13))[rank]):
                parts.append(
                    dict(
                        acc=0,
                        ids=list(range(n)),
                        active=[False] + [True] * (n - 1),
                        source="en_cc",
                        offset=0,
                        document=f"{rank}.{i}",
                    )
                )
            result = []
            for cache in (False, True):
                torch.manual_seed(42)
                c = recipe("tiny")
                c.update(
                    defer_sync=True,
                    activation_gib=44 if cache else 0,
                    min_power=7 if cache else 0,
                    ce_live_gib=57 if cache else 0,
                    ce_chunk=8,
                )
                pair = Pair(c, variant, history=variant != "low")
                groups = group_parameters(pair)
                model = wrap(Objective(pair), device, False)
                opt = torch.optim.AdamW(groups, lr=0)
                run = dict(
                    config=c,
                    variant=variant,
                    layout=dict(accumulation=1, sharded=False),
                    horizon=3815,
                    branch=0,
                    seed=42,
                )
                stats = update(pair, model, opt, None, None, device, run, parts, 1)
                assert stats["cached_ce_rows"] == (stats["active_targets"] if cache else 0)
                grads = torch.cat(
                    [p.grad.reshape(-1) for p in pair.parameters() if p.grad is not None]
                )
                states = torch.cat([p.detach().reshape(-1) for p in pair.parameters()])
                result.append((grads, states))
                other = grads.clone()
                dist.broadcast(other, 0)
                torch.testing.assert_close(other, grads, atol=1e-7, rtol=1e-6)
            for x, y in zip(*result):
                torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-5)
            if not rank:
                print(
                    variant,
                    "max grad/parameter errors",
                    [float((x - y).abs().max()) for x, y in zip(*result)],
                    flush=True,
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(worker, (tmp + "/rdv",), nprocs=2)

"""Gloo agreement, rank-local state and uneven objective normalization. No optimizer."""

import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from laland.hl_checkpoint import publish_pair, verify
from laland.hl_config import ownership, recipe
from laland.hl_model import Pair
from laland.hl_objective import Objective
from laland.hl_parallel import buckets, synchronize_count
from laland.hl_train import launch_state
from laland.release import agree


def worker(rank, path):
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    dist.init_process_group("gloo", init_method=(path / "rdv").as_uri(), rank=rank, world_size=2)
    try:
        with pytest.raises(ValueError, match="rank 1"):
            agree(data="test", variant="low" if rank else "slow")
        # A worker seeing a conflicting destination must veto the check on all ranks.
        out = path / f"worker-{rank}"
        out.mkdir()
        args = SimpleNamespace(out=out, resume=None, parent=None, foundation=None, steps=1)
        run = dict(branch=0, origin=0, horizon=2, config=recipe("tiny"))
        store = SimpleNamespace(windows=lambda split: 4)
        assert launch_state(args, run, store) is None
        if rank == 1:
            (out / ".writer").touch()
        with pytest.raises(RuntimeError, match="Output already active"):
            launch_state(args, run, store)
        denom = synchronize_count(rank + 1, torch.device("cpu"))
        assert denom == 3
        term = torch.tensor([2 * (rank + 1) ** 2 / denom])
        dist.all_reduce(term)
        assert torch.allclose(term / 2, torch.tensor([5 / 3]))
        items = list(buckets({rank: [rank]}, False))
        assert len(items) == 2 and items[rank][1] and not items[1 - rank][1]
        torch.manual_seed(1)
        m = Pair(recipe("tiny"))
        dest = publish_pair(
            path, {"world": 2}, 1, Objective(m).state_dict(), {"rank": rank}, ownership(m), 1.0
        )
        assert verify(dest, training=True)["step"] == 1
        assert torch.load(dest / f"rank-{rank}.pt", weights_only=True)["rank"] == rank
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_distributed_without_training(tmp_path):
    mp.spawn(worker, args=(tmp_path,), nprocs=2)

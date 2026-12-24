"""Gloo agreement, rank-local state and uneven objective normalization. No optimizer."""

import argparse
import os
import sys
from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from laland.hl_checkpoint import publish_pair, verify
from laland.hl_config import ownership, recipe
from laland.hl_data import fixture, pack
from laland.hl_model import Pair
from laland.hl_objective import Objective
from laland.hl_parallel import buckets, synchronize_count
from laland.hl_segments import align, segment_gradients
from laland.hl_train import launch_state, options, prepare
from laland.release import agree


def worker(rank, path):
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    dist.init_process_group(
        "gloo",
        init_method=(path / "rdv").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        with pytest.raises(ValueError, match="rank 1"):
            agree(data="test", variant="low" if rank else "slow")
        opts = options(argparse.ArgumentParser()).parse_args(
            [
                "--size",
                "tiny",
                "--variant",
                "low",
                "--steps",
                "4",
                "--data",
                str(path / "store"),
                "--save-every",
                str(2 + rank),
            ]
        )
        with pytest.raises(ValueError, match="save_every"):
            prepare(opts, "train")
        opts.save_every = None if rank else 250
        c, _, _, base = prepare(opts, "train")
        assert base["save_every"] == 250
        # A single bad mount must not leave its peer waiting in agree().
        low = Pair(c, "low").eval()
        foundation = publish_pair(
            path, base, 2, Objective(low).state_dict(), {"rank": rank}, ownership(low), 1.0
        )
        opts.foundation = foundation
        assert prepare(opts, "train")[3]["branch"] == 2
        if rank:
            opts.foundation = path / "absent"
        with pytest.raises(RuntimeError, match="rank 1: FileNotFoundError.*absent"):
            prepare(opts, "train")
        opts.foundation = None
        if rank:
            opts.data = path / "wrong_width"
        with pytest.raises(RuntimeError, match="rank 1: ValueError: Wrong token store"):
            prepare(opts, "train")
        if rank:
            opts.data = None
        with pytest.raises(RuntimeError, match="rank 1: ValueError: Need a released"):
            prepare(opts, "train")
        opts.data = path / "store"
        assert prepare(opts, "train")[3] == base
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
        # Only rank 0 has an active long document. Both ranks must replay the same
        # segments, and their reduced derivative must match the unpadded reference.
        objective = Objective(m).eval()
        ids = torch.arange(33)[None]
        valid = ids.ne(0)
        context = (["test"], [0], 42, 0)
        ref = deepcopy(objective)
        segment_gradients(ref, (ids, valid, *context), None, 1 / 32, 8, segment=8, group=2)
        params = [p for p in objective.parameters() if p.requires_grad]
        gradients = [p.grad for p in ref.parameters() if p.requires_grad]
        wrapped = torch.nn.parallel.DistributedDataParallel(objective, find_unused_parameters=True)
        args = (ids, valid, *context) if not rank else (ids[:, :2], valid[:, :2] & False, *context)
        aligned = align(args, segment=8)
        assert aligned[0].shape == ids.shape
        segment_gradients(wrapped, aligned, None, 2 / 32, 8, segment=8, group=2)
        for p, g in zip(params, gradients, strict=True):
            torch.testing.assert_close(p.grad, g, atol=1e-6, rtol=1e-6)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_distributed_without_training(tmp_path):
    pack(fixture(tmp_path / "raw"), tmp_path / "store", 32)
    pack(tmp_path / "raw" / "input.json", tmp_path / "wrong_width", 64)
    mp.spawn(worker, args=(tmp_path,), nprocs=2)

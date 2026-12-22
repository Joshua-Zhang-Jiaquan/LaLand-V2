"""Gradient parity for context groups, including frozen teacher, history and replay."""

import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from laland.config import recipe
from laland.model import LaLand
from laland.objective import backward_example, plan
from laland.packing import Example
from laland.parallel import Distribution
from laland.train import frozen_teacher


def worker(rank, init):
    torch.set_num_threads(1)
    torch.manual_seed(711)
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=2)
    try:
        c = recipe("tiny")
        m = LaLand(c)
        teacher = frozen_teacher(m)
        ex = Example(torch.randint(12, 512, (901,)).tolist(), [True] * 901, answers={880: [16]})
        row = dict(step=42, auxiliary_block_stride=4, backbone_frozen=False)
        tasks, totals = plan([ex], row, c, "full")
        assert totals["router"] == 1
        idx, group = Distribution(2, rank).assign(tasks, 241)
        assert idx == [0] and group.size == 2

        def compute(g):
            m.zero_grad(set_to_none=True)
            losses = backward_example(m, teacher, tasks[0], totals, 241, False, g, seed=343)
            gradients = torch.cat(
                [
                    (p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                    for p in m.parameters()
                ]
            )
            return torch.tensor([float(losses[k]) for k in sorted(totals)]), gradients

        expected = compute(None)
        actual = compute(group)
        for tensor, target in zip(actual, expected):
            dist.all_reduce(tensor)
            torch.testing.assert_close(tensor, target, rtol=1e-4, atol=1e-5)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_segment_parallel(tmp_path):
    mp.spawn(worker, args=((tmp_path / "group").as_uri(),), nprocs=2)


def launch_worker(rank, init, root):
    """Real Gloo collectives. No model, probe run or optimizer is needed."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from laland.release import check_launch, check_target

    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=2)
    try:
        common = dict(
            size="1b", variant="full", cap=1048576, until=45000, resume=root / "a", out=root
        )
        check_launch(SimpleNamespace(**common), "train", "manifest")
        for field, different in [
            ("size", "pilot"),
            ("variant", "baseline"),
            ("cap", 65536),
            ("until", 20),
            ("out", root / "other"),
            ("resume", root / "b"),
            ("resume", None),
            ("resume", root / "missing"),
            ("data_parallel_only", True),
        ]:
            args = SimpleNamespace(**common)
            if rank:
                setattr(args, field, different)
            with pytest.raises(ValueError, match="rank 1 differs"):
                check_launch(args, "train", "manifest")
        with pytest.raises(ValueError, match="phase"):
            check_launch(SimpleNamespace(**common), "probe" if rank else "train", "manifest")
        with patch("laland.release.require_probe") as validate:
            for field in ("manifest", "size", "variant", "target", "directory"):
                info = dict(
                    manifest="manifest", size="1b", variant="full", target={}, directory=root
                )
                if rank:
                    info[field] = "other"
                with pytest.raises(ValueError, match="Distributed launch mismatch"):
                    check_target(**info)
            validate.assert_not_called()
            check_target(root, "manifest", "1b", "full", {})
            assert validate.call_count == int(rank == 0)
            validate.side_effect = ValueError("invalid evidence")
            with pytest.raises(ValueError, match="invalid evidence"):
                check_target(root, "manifest", "1b", "full", {})
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_launch_agreement(tmp_path):
    (tmp_path / "a").write_bytes(b"first checkpoint")
    (tmp_path / "b").write_bytes(b"other checkpoint")
    mp.spawn(launch_worker, args=((tmp_path / "launch").as_uri(), tmp_path), nprocs=2)

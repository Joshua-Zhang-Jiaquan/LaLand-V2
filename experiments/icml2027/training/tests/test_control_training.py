"""Matched baselines use the same rank denominators, optimizer, sampling and replay."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from training import execution, train
from training.config import Recipe, identity
from training.qualification import sample
from training.targets import Targets


def test_controls_recipe():
    good = Recipe(id="dense", steps=512, model="controls", architecture={"family": "dense"})
    assert good.lr(32, 32 * 524288) == Recipe(id="objective", steps=512).lr(32, 32 * 524288)
    for opts in (
        {"family": "other"},
        {"family": "dense", "decoder": "diffusion"},
        {"family": "linear", "supervision": "gain"},
        {"family": "dense", "window": 512},
        {"family": "hybrid", "refinement": "diffusion"},
    ):
        with pytest.raises(ValueError):
            replace(good, architecture=opts)
    larger = replace(good, architecture={"family": "window", "size": "1b", "tile": 64})
    assert larger.lr(64, 64 * 524288) == pytest.approx(0.0002)


class Rows:
    def __init__(self):
        self.ids = torch.randint(0, 96, (16, 128), generator=torch.Generator().manual_seed(81))
        self.rows = [
            dict(task="span", answers=[[96, 100]]) if i % 4 == 0 else dict(task="plain", answers=[])
            for i in range(16)
        ]

    def get(self, j):
        labels = torch.zeros(128, dtype=torch.bool)
        if self.rows[j]["answers"]:
            labels[96:100] = True
        return self.ids[j].numpy(), labels.numpy()


def train_controls(rank, url):
    import controls

    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=url)
    try:
        cpu = torch.device("cpu")
        data = Rows()
        for family in ("dense", "window", "linear", "sparse", "hybrid"):
            recipe = Recipe(
                id=family,
                model="controls",
                steps=2,
                architecture={"family": family, "decoder": "ar"},
                policy=[1, 32, 32],
            )
            preset = controls.preset
            torch.manual_seed(14)
            with patch.object(controls, "preset", lambda **kw: preset(**{**kw, "size": "tiny"})):
                student = recipe.build()
            extra = Targets(student.cfg, None, None)
            assert not extra.labels
            net = DDP(student, broadcast_buffers=False, gradient_as_bucket_view=True)
            opt = train.optimizer(net, False)
            for step in (1, 2):
                meter = execution.Trace(cpu)
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                    metrics = train.update(
                        net, opt, data, 8 * (step - 1), 128, 8, step, cpu, recipe, extra, meter
                    )
                assert metrics["router"] == metrics["state_loss"] == 0
                assert (
                    metrics["denoise"] > 0
                    and metrics["answers"] > 0
                    and metrics["answer_count"] == 8
                )
                assert metrics["objective"] == pytest.approx(
                    0.99 * metrics["denoise"] + 0.01 * metrics["answers"]
                )
                assert torch.isfinite(sample(net, opt)).all()
                counts = execution.reduce_ops([meter.finish(net, opt)])
                assert counts["total"]["matrix_flops"] > 0
    finally:
        dist.destroy_process_group()


def test_packed_gloo_controls(tmp_path):
    pytest.importorskip("controls")
    mp.start_processes(
        train_controls, args=((tmp_path / "init").as_uri(),), nprocs=2, start_method="spawn"
    )


def test_control_public_api():
    pytest.importorskip("controls")
    pytest.importorskip("evaluation.controls")
    recipe = Recipe(id="hybrid", model="controls", steps=128, architecture={"family": "hybrid"})
    dev, links = train.development_api(recipe)
    assert callable(dev.evaluate) and callable(dev.aggregate) and callable(dev.gate)
    assert callable(links.linked_evaluate) and callable(links.linked_aggregate)
    assert identity("controls") != identity("research")

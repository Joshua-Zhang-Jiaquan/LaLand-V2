"""Use the actual tiny legacy model. No production rows, releases, or held-outs."""

import itertools
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from data import read
from model import LaLaLanD, corruption, tiny
from torch.nn.parallel import DistributedDataParallel as DDP

from training.config import ENDS, STEPS, Recipe
from training.objective import Batch, combine
from training.store import Charge, append, prune, publish, reconcile, restore
from training.train import backward, optimizer


class TinyData:
    def __init__(self):
        g = torch.Generator().manual_seed(14)
        self.x = torch.randint(0, 96, (8, 288), generator=g)
        self.a = torch.zeros_like(self.x, dtype=torch.bool)
        self.rows = [dict(answers=[]) for _ in range(8)]
        for j, start, k in [(2, 128, 4), (6, 96, 3)]:
            self.a[j, start : start + k] = True
            self.rows[j]["answers"] = [[start, start + k]]

    def get(self, j):
        return self.x[j].numpy(), self.a[j].numpy()


def two_ranks(rank, store):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=store)
    try:
        torch.manual_seed(875)
        model = LaLaLanD(tiny(True))
        net = DDP(model, gradient_as_bucket_view=True, broadcast_buffers=False)
        data = TinyData()
        recipe = Recipe(id="test", seed=83, steps=128, answer_weight=0.1, policy=[1, 128, 32])
        batch = Batch.from_rows(data.rows, 288)
        stat = torch.zeros(4)
        for j in range(8):
            x = data.x[j : j + 1]
            a = data.a[j : j + 1]
            ce, r, m = model(x, *corruption(x, a, 83 + 64 * 77 + j), segment=96)
            linked = bool(a.any())
            ((0.1 / 7 if linked else 0.9 / (6 * 288)) * ce + 0.05 / 8 * r).backward()
            stat[int(linked)] += ce.detach()
            stat[2] += r.detach()
            stat[3] += m.detach()
        grads = [p.grad.clone() for p in model.parameters()]
        for packed in (False, True):
            net.zero_grad(set_to_none=True)
            actual = backward(
                net, data, 0, data.rows, 77, batch, torch.device("cpu"), recipe, packed
            )
            torch.testing.assert_close(stat, actual[[0, 1, 2, 4]], atol=1e-4, rtol=1e-4)
            for p, g in zip(model.parameters(), grads, strict=True):
                torch.testing.assert_close(p.grad, g, atol=2e-5, rtol=1e-4)
    finally:
        dist.destroy_process_group()


def test_global_uneven_ddp(tmp_path):
    # With serial accumulation the second rank has no labels on either microbatch.
    mp.start_processes(
        two_ranks, args=((tmp_path / "init").as_uri(),), nprocs=2, start_method="spawn"
    )


@pytest.mark.parametrize("answer,route", itertools.product([False, True], repeat=2))
def test_factorial(answer, route):
    recipe = Recipe(id="factorial", steps=512, answer_norm=answer, router_norm=route)
    batch = Batch(16384, 8, 6, 7)
    result = (torch.tensor([2.0, 7.0, 3.0, 5.0]), torch.ones(4), torch.tensor(0.25))
    loss, stat = combine(result, torch.tensor([False, True, False, False]), batch, recipe, 2)
    expected = 2 * (
        0.99 * 10 / (6 * 16384)
        + 0.01 / (1 if answer else 16384)
        + 0.05 * 0.5 / (1 if route else 16384)
    )
    assert loss.item() == pytest.approx(expected)
    assert batch.report(stat.tolist(), recipe)["objective"] == pytest.approx(expected / 2)
    if not answer and not route:
        assert loss.item() * 16384 == pytest.approx(2 * (0.99 * 10 / 6 + 0.01 + 0.05 * 0.5))


def test_budgets():
    assert ENDS == (8834, 10882, 11394, 11650, 11778)
    assert sum(n * b for _, n, b in STEPS) == 10**10
    recipe = Recipe(id="test", steps=128)
    extended = replace(recipe, steps=11778)
    assert recipe.fixed() == extended.fixed()
    assert recipe.lr(128, 67108864) == extended.lr(128, 67108864)
    assert extended.lr(11778, 10**10) == pytest.approx(0.00003)
    with pytest.raises(ValueError):
        replace(recipe, answer_weight=float("nan"))


@pytest.mark.parametrize(
    "family,options",
    [("research", {"copy_dim": 64}), ("controls", {"family": "window"})],
)
def test_packed_defaults_are_resolved_before_receipts(family, options):
    kwargs = dict(id="transfer", model=family, steps=128)
    assert Recipe(id="legacy", steps=128).policy == [12, 1536, 64]
    assert Recipe(**kwargs, architecture=options).policy == [12, 1536, 64]
    kwargs["architecture"] = {"size": "1b", **options}
    run = Recipe(**kwargs)
    assert run.policy == [1, 1024, 60]
    assert Recipe(**kwargs, policy="auto").fixed() == run.fixed()
    assert Recipe(steps=512, **run.fixed()).fixed() == run.fixed()
    assert Recipe(**kwargs, policy=None).policy is None
    assert Recipe(**kwargs, policy=[2, 512, 56]).policy == [2, 512, 56]
    with pytest.raises(ValueError, match="packed policy"):
        Recipe(**kwargs, policy="unknown")


def test_checkpoint_and_history(tmp_path):
    m = torch.nn.Linear(3, 2)
    o = optimizer(m, False)
    m(torch.ones(1, 3)).sum().backward()
    o.step()
    w = m.weight.clone()
    meta = dict(step=1, tokens=524288, recipe=Recipe(id="run", steps=2).fixed())
    path = tmp_path / "step-000001.pt"
    publish(path, m, o, meta)
    digest = read(tmp_path / "latest.json")["sha256"]
    o.step()
    assert restore(path, m, o, meta, digest) == meta
    torch.testing.assert_close(m.weight, w)
    assert o.state[m.weight]["step"].item() == 1
    with pytest.raises(ValueError, match="lineage"):
        restore(path, m, o, dict(recipe={}), digest)
    with path.open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="checkpoint"):
        restore(path, m, o, meta, digest)
    log = tmp_path / "training.jsonl"
    append(log, dict(step=1))
    append(log, dict(step=2))
    reconcile(tmp_path, 1)
    assert read(log)["step"] == 1
    assert read(next(tmp_path.glob("replayed-*.jsonl")))["step"] == 2
    c = Charge(tmp_path, 8)
    c.record(1, "update")
    assert Charge(tmp_path, 8).previous > 0


def test_prune(tmp_path):
    for i in (2, 128, 256, 384, 512, 640, 768, 896):
        (tmp_path / f"step-{i:06d}.pt").touch()
    (tmp_path / "pins.json").write_text("[512]")
    prune(tmp_path, dict(step=896, best={"0": [1.0, 256]}, pins=[384]))
    assert sorted(int(p.stem[5:]) for p in tmp_path.glob("*.pt")) == [128, 256, 384, 512, 768, 896]

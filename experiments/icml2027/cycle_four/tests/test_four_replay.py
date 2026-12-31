"""Synthetic CPU optimizer, no distributed processes or private datasets."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from cycle_four import replay
from cycle_four.campaign import Recipe, design
from data import read, save
from training import train
from training.store import publish


def bundle(step):
    start, n, b, count = next(x for x in train.bundles() if x[0] <= step < x[0] + x[3])
    return SimpleNamespace(start=start, rows=range(count * b)), n, b


@pytest.mark.parametrize(
    "start,stop",
    [
        (120, 8834),
        (127, 8834),
        (8832, 8834),
        (8833, 8834),
        (8834, 8954),
        (8835, 8954),
        (8954, 10882),
        (10882, 11002),
        (11394, 11514),
        (11650, 11770),
        (11770, 11778),
        (11777, 11778),
    ],
)
def test_restarts(tmp_path, start, stop):
    recipe = Recipe(**design("F2", stop))
    net = SimpleNamespace(module=torch.nn.Linear(2, 2))
    net.parameters = net.module.parameters
    opt = train.optimizer(net.module, False)
    end = min(start + 2, stop)

    def update(net, opt, data, begin, n, b, step, device, recipe, extra, trace):
        assert (n, b) == train.STEPS[step - 1][1:]
        tokens = sum(w * batch for _, w, batch in train.STEPS[:step])
        assert all(g["lr"] == recipe.lr(step, tokens) for g in opt.param_groups)
        assert begin == (step - data.start) * b
        opt.zero_grad(set_to_none=True)
        loss = net.module(torch.ones(1, 2) * (step / 512)).square().mean()
        loss.backward()
        opt.step()
        value = loss.detach().item()
        return dict(
            denoise=value,
            answers=0.0,
            router=0.0,
            state_loss=0.0,
            objective=value,
            grad=0.0,
            background=0.0,
        )

    def advance(fn, step, trace=None):
        data, n, b = bundle(step)
        for g in opt.param_groups:
            g["lr"] = recipe.lr(step, replay.TOKENS[step])
        return fn(net, opt, data, (step - data.start) * b, n, b, step, "cpu", recipe, None, trace)

    def commit(step):
        path = tmp_path / f"step-{step:06d}.pt"
        meta = dict(step=step, tokens=replay.TOKENS[step])
        publish(path, net.module, opt, meta)
        return path, meta, read(tmp_path / "latest.json")["sha256"]

    def restore(path, meta, digest):
        replay.checked_restore(path, net.module, opt, meta, digest)

    advance(update, start)
    for state in opt.state.values():
        state["step"].fill_(start)
    base = commit(start)
    cursor = replay.boundary(tmp_path, recipe)
    for step in range(start + 1, end + 1):
        advance(update, step)
    expected = train.sample(net, opt)
    restore(*base)
    monitor = replay.Restart(update, None, tmp_path, cursor)
    with (
        patch.object(train, "gather", lambda x: [x] * 8),
        patch.object(train.dist, "get_rank", return_value=0),
        patch.object(replay, "next_bundle", lambda root, i, n, b: bundle(i)[0]),
    ):
        for step in range(start + 1, end + 1):
            if step - 1 in train.STARTS:
                checkpoint = base if step == start + 1 else commit(step - 1)
                advance(monitor, step, object())
                restore(*checkpoint)
            advance(monitor, step)
    assert monitor.expected == end + 1 and not monitor.pending
    assert torch.equal(train.sample(net, opt), expected)
    assert all(state["step"].item() == end for state in opt.state.values())
    stats = read(tmp_path / f"restart-{start}.json")
    assert stats["checkpoint"] == cursor
    assert [u["step"] for u in stats["updates"]] == [start + 1, end]
    assert all(
        len(item["checks"]) == 8 and all(c["exact"] for c in item["checks"])
        for item in stats["updates"]
    )
    assert stats["credited_positions"] == replay.TOKENS[end] - replay.TOKENS[start]
    assert stats["discarded_positions"] == replay.POSITIONS[start] + replay.POSITIONS[end - 1]


def test_boundaries(tmp_path):
    cfg = Recipe(**design("F1", 120))
    assert replay.boundary(tmp_path, cfg) is None
    assert len(replay.ROWS) == 11778 and replay.TOKENS[-1] == 10**10
    assert replay.POSITIONS[8833] == 15936 * 16
    save(tmp_path / "latest.json", dict(step=120, file="step-000120.pt", sha256="a" * 64))
    with pytest.raises(ValueError, match="dirty"):
        replay.boundary(tmp_path, cfg)
    with pytest.raises(ValueError, match="invalid development"):
        replay.boundary(tmp_path, Recipe(**design("F1", 8954)))
    with pytest.raises(ValueError, match="invalid checkpoint"):
        replay.last_milestone(119)
    assert [replay.last_milestone(i) for i in (120, 127, 128, 8833, 8834, 8953, 8954)] == [
        120,
        120,
        128,
        6144,
        8834,
        8834,
        8954,
    ]


def test_metric_trace_and_reducer_checks(tmp_path):
    recipe = Recipe(**design("H1", 120))
    net = SimpleNamespace(_has_rebuilt_buckets=False)
    opt = SimpleNamespace(param_groups=[{}])
    metrics = dict(
        denoise=1.0,
        answers=0.0,
        router=0.0,
        state_loss=0.0,
        objective=1.0,
        grad=0.0,
        background=0.0,
    )
    monitor = replay.Restart(lambda *args: metrics, None, tmp_path, None)

    def go(step, trace=None):
        opt.param_groups[0]["lr"] = recipe.lr(step, replay.TOKENS[step])
        monitor(net, opt, None, (step - 1) * 32, 16384, 32, step, "cpu", recipe, None, trace)

    go(1)
    with pytest.raises(ValueError, match="missing execution"):
        go(2)
    go(2, object())
    go(2)
    net._has_rebuilt_buckets = True
    with pytest.raises(ValueError, match="DDP changed"):
        go(3)
    net._has_rebuilt_buckets = False
    metrics["grad"] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        go(3)


@pytest.mark.parametrize("corrupt", ["counter", "moment", "weight"])
def test_reject_corrupt_adam(tmp_path, corrupt):
    model = torch.nn.Linear(2, 2)
    opt = train.optimizer(model, False)
    model(torch.ones(1, 2)).sum().backward()
    opt.step()
    state = opt.state[model.weight]
    with torch.no_grad():
        if corrupt == "counter":
            state["step"].fill_(2)
        elif corrupt == "moment":
            state["exp_avg_sq"].fill_(-1)
        else:
            model.weight.fill_(float("nan"))
    path = tmp_path / "step-000001.pt"
    publish(path, model, opt, dict(step=1, tokens=replay.TOKENS[1]))
    with pytest.raises(ValueError, match="invalid restored"):
        replay.checked_restore(path, model, opt, {}, read(tmp_path / "latest.json")["sha256"])

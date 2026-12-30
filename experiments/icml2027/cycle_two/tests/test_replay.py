"""Synthetic arithmetic only. These tests do not start distributed workers."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from confirmation_training.binding import bind
from cycle_two import replay
from data import read, save
from training import train
from training.config import Recipe
from training.store import publish


def test_fixed_buckets_with_local_ddp_hook():
    fake = pytest.importorskip("torch.testing._internal.distributed.fake_pg")
    dist = torch.distributed
    if dist.is_initialized():
        pytest.skip("test needs a fresh CPU process group")

    def local_hook(state, bucket):
        future = torch.futures.Future()
        future.set_result(bucket.buffer())
        return future

    # Exercise the actual DDP reducer. The hook only echoes this process's gradients.
    dist.init_process_group("fake", rank=0, world_size=8, store=fake.FakeStore())
    try:
        net = replay.fixed_ddp(
            torch.nn.Linear(4, 2),
            bucket_cap_mb=64,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
        net.register_comm_hook(None, local_hook)
        assert net.find_unused_parameters and not net.static_graph
        for _ in range(3):
            net.zero_grad(set_to_none=True)
            net(torch.ones(1, 4)).sum().backward()
            assert not net._has_rebuilt_buckets
    finally:
        dist.destroy_process_group()


def test_existing_run_binding():
    previous = bind(train.run, identity=lambda _: "test", score=lambda: None)
    wrapper = replay.bind_run(previous)
    with (
        patch.object(replay, "bind", wraps=bind) as binding,
        patch.object(replay, "boundary", return_value=None),
        patch.object(train.dist, "get_rank", side_effect=RuntimeError("before initialization")),
    ):
        with pytest.raises(RuntimeError, match="before initialization"):
            wrapper(Recipe(id="test", steps=120), None, None, None, None)
    assert binding.call_args.args[0] is previous
    assert binding.call_args.kwargs["DDP"] is replay.fixed_ddp
    assert binding.call_args.kwargs["update"].update is train.update
    assert train.run.__globals__["DDP"] is torch.nn.parallel.DistributedDataParallel


@pytest.mark.parametrize("stop", [512, 2048])
@pytest.mark.parametrize("drift", [False, True])
def test_resume_two_steps(tmp_path, stop, drift):
    start = replay.PREVIOUS[stop]
    recipe = Recipe(id="test", steps=stop)
    net = SimpleNamespace(module=torch.nn.Linear(2, 2))
    net.parameters = net.module.parameters
    opt = train.optimizer(net.module, False)
    data = SimpleNamespace(rows=range(128 * 32))
    calls = []

    def update(net, opt, data, begin, n, b, step, device, recipe, extra, trace):
        assert all(
            group["lr"] == recipe.lr(step, step * replay.POSITIONS) for group in opt.param_groups
        )
        assert begin == ((step - 1) % 128) * b
        calls.append(step)
        opt.zero_grad(set_to_none=True)
        loss = net.module(torch.ones(1, 2) * (step / 512)).square().mean()
        loss.backward()
        opt.step()
        value = loss.detach().item() + int(drift and len(calls) == 4)
        return dict(
            denoise=value,
            answers=0.0,
            router=0.0,
            state_loss=0.0,
            objective=value,
            grad=0.0,
            background=0.0,
        )

    def advance(fn, step):
        for group in opt.param_groups:
            group["lr"] = recipe.lr(step, step * replay.POSITIONS)
        return fn(
            net, opt, data, ((step - 1) % 128) * 32, 16384, 32, step, "cpu", recipe, None, None
        )

    advance(update, start)
    for state in opt.state.values():
        state["step"].fill_(start)
    path = tmp_path / f"step-{start:06d}.pt"
    meta = dict(step=start, tokens=start * replay.POSITIONS)
    publish(path, net.module, opt, meta)
    cursor = replay.boundary(tmp_path, recipe)
    advance(update, start + 1)
    advance(update, start + 2)
    expected = train.sample(net, opt)
    train.restore(path, net.module, opt, meta, cursor["sha256"])
    calls.clear()
    monitor = replay.Monitor(update, tmp_path, cursor)
    receipt = tmp_path / f"restart-{start}.json"
    with (
        patch.object(train, "gather", lambda x: [x] * 8),
        patch.object(train.dist, "get_rank", return_value=0),
    ):
        advance(monitor, start + 1)
        assert not receipt.exists()
        if drift:
            with pytest.raises(ValueError, match="replay mismatch"):
                advance(monitor, start + 2)
            assert not receipt.exists()
            return
        advance(monitor, start + 2)
    assert calls == [start + 1, start + 2] * 2
    stats = read(receipt)
    assert stats["checkpoint"] == read(tmp_path / "latest.json") == cursor
    assert stats["discarded_positions"] == stats["credited_positions"] == 1048576
    assert all(
        len(item["checks"]) == 8 and all(c["exact"] for c in item["checks"])
        for item in stats["updates"]
    )
    assert all(state["step"].item() == start + 2 for state in opt.state.values())
    assert torch.equal(train.sample(net, opt), expected)
    with pytest.raises(ValueError, match="unexpected training cursor"):
        advance(monitor, start + 2)


def test_schedule_and_trace(tmp_path):
    cfg = Recipe(id="test", steps=120)
    assert replay.boundary(tmp_path, cfg) is None
    save(tmp_path / "latest.json", dict(step=119, file="step-000119.pt"))
    with pytest.raises(ValueError, match="fresh"):
        replay.boundary(tmp_path, cfg)
    with pytest.raises(ValueError, match="boundary"):
        replay.boundary(tmp_path, Recipe(id="test", steps=512))
    fake = SimpleNamespace(param_groups=[])
    metrics = dict(
        denoise=1.0,
        answers=0.0,
        router=0.0,
        state_loss=0.0,
        objective=1.0,
        grad=0.0,
        background=0.0,
    )
    monitor = replay.Monitor(lambda *args: metrics, tmp_path, None)

    def go(step, trace=None):
        monitor(None, fake, None, 0, 16384, 32, step, "cpu", cfg, None, trace)

    go(1)
    go(2, object())
    go(2)
    metrics["background"] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        go(3)

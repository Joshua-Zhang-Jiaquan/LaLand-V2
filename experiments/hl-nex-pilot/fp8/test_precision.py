from collections import Counter
from contextlib import nullcontext

import pytest
import torch
from laland.hl_config import recipe
from laland.hl_model import Pair
from laland.hl_objective import Objective, group_parameters
from laland.hl_train import update
from precision import BWD, FWD, FP8Linear, fp8_training, product, projections, quantize


def test_target_selection():
    with torch.device("meta"):
        model = Pair(recipe("pilot"), "iterative", True)
    selected = list(projections(model))
    assert len(selected) == 152
    assert sum(layer.weight.numel() for layer in selected) == 332660736
    assert all(layer.weight is not model.high.feedback.weight for layer in selected)


@pytest.mark.parametrize("dtype", [FWD, BWD])
def test_scale(dtype):
    for x in (
        torch.zeros(13, 16),
        torch.linspace(-1e-8, 1e-8, 208).reshape(13, 16),
        torch.randn(13, 16),
    ):
        q, s = quantize(x, dtype)
        assert s > 0 and torch.isfinite(q.float()).all()
        assert (q.float() * s - x).norm() <= 0.09 * x.norm()


def test_no_cpu_fallback():
    q, s = quantize(torch.ones(16, 16), FWD)
    with pytest.raises(RuntimeError, match="CUDA"):
        product(q, q, s, s, False)


def test_padded_linear():
    torch.manual_seed(7)
    x = torch.randn(17, 3, 128, requires_grad=True)
    w = torch.randn(64, 128, requires_grad=True)
    s = Counter()
    y = FP8Linear.apply(x, w, s, True)
    g = torch.randn_like(y)
    dx, dw = torch.autograd.grad(y, (x, w), g)
    assert s == dict(forward=1, backward=2, padded_rows=13)
    for a, b in [
        (y, x @ w.T),
        (dx, g.float() @ w),
        (dw, g.float().flatten(0, 1).T @ x.flatten(0, 1)),
    ]:
        assert (a.float() - b).norm() / b.norm() < 0.12


def tiny(use_fp8):
    torch.manual_seed(42)
    config = recipe("tiny")
    config.update(defer_sync=True, activation_gib=0, ce_chunk=8)
    model = Pair(config, "iterative", True)
    params = list(model.parameters())
    objective = Objective(model)
    opt = torch.optim.AdamW(group_parameters(model), lr=0)
    run = dict(
        config=config,
        variant="iterative",
        layout=dict(accumulation=1, sharded=False),
        horizon=3815,
        branch=954,
        seed=42,
    )
    pieces = [
        dict(
            acc=0,
            ids=list(range(n)),
            active=[False] + [True] * (n - 1),
            source="en_cc",
            offset=0,
            document=str(n),
        )
        for n in (17, 11)
    ]
    first = model.low.early[0].ff[1].weight.detach().clone()
    losses = []
    with fp8_training(model, reference=True, min_rows=1) if use_fp8 else nullcontext() as counts:
        for step in (1251, 1252, 1253):
            stats = update(
                model, objective, opt, None, None, torch.device("cpu"), run, pieces, step
            )
            assert all(0 < v < float("inf") for v in stats["grad"].values())
            losses.append(stats["ce"])
        assert all(a is b for a, b in zip(params, model.parameters(), strict=True))
        assert not torch.equal(first, model.low.early[0].ff[1].weight)
        if use_fp8:
            assert counts["forward"] and counts["backward"]
            model.eval()
            before = counts.copy()
            x = torch.randn(21, config["low"][0])
            layer = model.low.early[0].qkv
            assert torch.equal(layer(x), torch.nn.functional.linear(x, layer.weight))
            assert counts == before
    assert all("forward" not in vars(m) for m in projections(model))
    return losses


def test_iterative_updates():
    bf, fp = tiny(False), tiny(True)
    print("Tiny FP32 reference", bf, "FP8 emulation", fp)
    assert max(abs(a - b) for a, b in zip(bf, fp, strict=True)) < 0.1

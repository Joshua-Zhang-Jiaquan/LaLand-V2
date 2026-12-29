"""Real CPU BF16 model, generated teacher, full gradients and AdamW replay on 256 tokens."""

from hashlib import sha256

import pytest
import torch

from confirmation_qualify import worker, fixtures as f
from confirmation_schedule.plan import Schedule
from long_training import contract as c
from training import train, objective


def step(model, recipe, targets, opt, index):
    schedule = Schedule("confirmation", 42)
    gen = torch.Generator().manual_seed(index)
    x = torch.randint(0, 96, (2, 256), generator=gen)
    a = torch.zeros_like(x, dtype=torch.bool)
    a[1, -32:-28] = True
    masks = [
        objective.corruption(x[i : i + 1], a[i : i + 1], schedule.row_key("corruption", index, i))
        for i in (0, 1)
    ]
    rows = (x, *(torch.cat(group) for group in zip(*masks, strict=True)))
    extra = targets(None, [], rows, [schedule.row_key("latent", index, j) for j in range(2)])
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:
        g["lr"] = recipe.lr(index, c.TOKENS[index])
    watch = worker.Local(model)
    dtype = []
    hook = model.refiner.cells[0].qkv.register_forward_hook(
        lambda mod, x, out: dtype.append(out.dtype)
    )
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        ce, route, mass, state = model(*rows, **extra, policy=tuple(recipe.policy))
        loss = ce.sum() / 256 + state.sum() * 0.01
    loss.backward()
    hook.remove()
    assert dtype and all(d is torch.bfloat16 for d in dtype)
    assert all(x.grad is None for x in targets.teacher.parameters())
    local = watch.finish()
    actual = torch.cat([t.grad.flatten() for t in model.parameters() if t.requires_grad])
    torch.testing.assert_close(actual, local, rtol=0, atol=0)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    vectors = worker.vectors(model, opt, index)
    # Build eight different invented inputs whose arithmetic mean is the observed derivative.
    raw = local[None, :].repeat(8, 1)
    raw[0, 0] += 0.25
    raw[1, 0] -= 0.25
    result = worker.reference(raw, vectors[1], float(norm))
    assert result["local_spread"] > 0 and result["tolerance_ratio"] < 1.0
    assert worker.reference(raw, vectors[1] + 0.01, float(norm))["tolerance_ratio"] > 1.0
    return vectors


def test_real_small_step_frozen_teacher_backward_rebuild_and_replay():
    cpu = torch.device("cpu")
    recipe, model, targets = f.models(cpu)
    assert f.topology()["trainable"] == 56641
    opt = train.optimizer(model, False)
    values = step(model, recipe, targets, opt, 1)
    meta = dict(synthetic=True)
    raw = worker.snapshot(model, opt, meta)
    expected = sha256(raw).hexdigest()
    first = step(model, recipe, targets, opt, 2)
    again, second, teacher = f.models(cpu)
    next_opt = train.optimizer(second, False)
    assert worker.restore(raw, expected, second, next_opt, again, meta) == f.tensor_id(values[0])
    other = step(second, again, teacher, next_opt, 2)
    assert all(v == 0 for v in worker.restart_diff(first, other).values())
    with pytest.raises(ValueError, match="changed"):
        worker.restore(raw + b" ", expected, second, next_opt, again, meta)
    with pytest.raises(ValueError, match="identity"):
        worker.restore(raw, expected, second, next_opt, again, {"synthetic": False})

"""CPU-only guards around the synthetic frozen-target probe."""

import pytest
import torch
from campaign.latent_preflight import TinyBundle, check_gradients
from training.objective import Batch


def test_artificial_batch_uses_independent_generator():
    before = torch.random.get_rng_state()
    bundle = TinyBundle(128)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert Batch.from_rows(bundle.rows, 96) == Batch(96, 4, 3, 4)
    x, mask = bundle.get(3)
    assert mask.sum() == 4 and (x[:4] == x[mask]).all()
    assert torch.equal(bundle.ids, TinyBundle(128).ids)


def fixture():
    model = torch.nn.Module()
    model.refiner = torch.nn.Linear(4, 4)
    model.copy_head = torch.nn.Linear(4, 1)
    teacher = torch.nn.Linear(4, 4).eval().requires_grad_(False)
    model.copy_head(model.refiner(torch.ones(3, 4))).sum().backward()
    return model, teacher


def test_fails_on_unfrozen_teacher_and_missing_parameters():
    model, teacher = fixture()
    result = check_gradients(model, teacher)
    assert result["tensors"] == 4 and min(result["norms"].values()) > 0
    with pytest.raises(ValueError, match="mutable"):
        check_gradients(model, teacher.train())
    model.copy_head.weight.grad = None
    with pytest.raises(ValueError, match="unused"):
        check_gradients(model, teacher.eval())


def test_nonfinite_and_zero_gradients():
    model, teacher = fixture()
    model.refiner.bias.grad.fill_(float("nan"))
    with pytest.raises(ValueError, match="nonfinite"):
        check_gradients(model, teacher)
    for p in model.refiner.parameters():
        p.grad.zero_()
    with pytest.raises(ValueError, match="unexercised"):
        check_gradients(model, teacher)

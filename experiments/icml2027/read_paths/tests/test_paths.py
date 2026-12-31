import numpy as np
import pytest
import torch
from cycle_four.model import make
from donor_65.score import read
from source_far.observation import First

from read_paths import effects, columns
from read_paths.measure import mask_second, measure


def test_interactions_are_shared_over_orders():
    values = np.zeros((8, 3))
    for j in range(8):
        values[j] = (
            10 - (1 if j & 1 else 0) - (2 if j & 3 == 3 else 0) - (3 if j == 7 else 0)
        )
    a = effects(values)
    for key, want in dict(
        linear=3,
        sparse=2,
        pointer=1,
        total=6,
        without_linear=6,
        without_sparse=5,
        without_pointer=3,
    ).items():
        np.testing.assert_allclose(a[key], want, rtol=0, atol=1e-15)
    values[0, 0] = np.nan
    with pytest.raises(ValueError):
        effects(values)


def test_length_sign_and_pointer_leakage():
    raw = np.ones((110, 2, 8, 2, 256))
    raw[:, 1, 1::2] -= 0.1
    terms = columns(raw)
    assert np.allclose(terms["live_extra"]["linear"], 0.1)
    assert np.allclose(terms["off_65536"]["pointer"], 0)
    raw[0, 0, 5, 1, 1] += 0.5
    with pytest.raises(ValueError):
        columns(raw)


@torch.inference_mode()
def test_hook_cleanup_on_failure():
    model = make("F2", "tiny").eval()
    before = list(model.state_dict())
    with pytest.raises(ZeroDivisionError):
        with mask_second(model, 3):
            raise ZeroDivisionError
    assert not model.refiner.gates._forward_hooks
    assert list(model.state_dict()) == before
    with pytest.raises(ValueError, match="whole residual"):
        with mask_second(model, 1):
            pass
    with pytest.raises(ValueError):
        with mask_second(model, True):
            pass
    assert not model.refiner.gates._forward_hooks


@pytest.mark.parametrize("width", [512, 1024])
@torch.inference_mode()
def test_all_eight_gates_and_precision(width):
    torch.manual_seed(142)
    model = make("F2", "tiny").eval()
    x = torch.randint(0, 96, (1, width))
    x[:, -272:-248] = x[:, 32:56]
    original = {k: t.detach().clone() for k, t in model.state_dict().items()}
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        cost, native, maxerr, pages = measure(model, x, audit=True, fixture=True)
        past = model.commit(x[:, :-256])
        full = read(model, x, past)
        first = read(First(model, "no_feedback"), x, past)
    assert pages == full[0].flatten().tolist() and maxerr < 2e-5
    np.testing.assert_array_equal(native, full[1].numpy())
    np.testing.assert_allclose(cost[0], first[1].numpy(), rtol=0, atol=1e-5)
    np.testing.assert_allclose(cost[7], native, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(cost[:4, 1], cost[4:, 1])
    assert np.max(np.abs(cost[0] - cost[7])) > 0
    assert not model.refiner.gates._forward_hooks
    assert all(torch.equal(t, original[k]) for k, t in model.state_dict().items())

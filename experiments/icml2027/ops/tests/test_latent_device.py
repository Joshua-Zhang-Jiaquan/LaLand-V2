"""Check placement on full meta recipes and exact arithmetic on synthetic CPU data."""

from contextlib import nullcontext

import pytest
import torch
import architecture as a
from ops.latent_train import place_basis


def config(size, location):
    return a.preset(
        size, location=location, refinement="diffusion", rounds=2, retrieval="lexical",
        copy_dim=64, teacher_dim=640 if size == "1b" else 0, supervision="none",
    )


@pytest.mark.parametrize("size,width", [("200m", 160), ("1b", 256)])
@pytest.mark.parametrize("location", ["local", "persistent"])
def test_full_student_placement(size, width, location):
    with torch.device("meta"):
        original = a.build_model(config(size, location))
        assert original.refiner.target_basis.device.type == "cpu"
        with place_basis("meta"):
            current = a.build_model(config(size, location))
        assert all(t.is_meta for t in [*current.parameters(), *current.buffers()])
        assert current.refiner.target_basis.shape == (640, width)
        assert list(current.state_dict()) == list(original.state_dict())
        assert "refiner.target_basis" not in current.state_dict()


@pytest.mark.parametrize("location", ["local", "persistent"])
def test_frozen_basis_and_every_gradient_unchanged(location):
    c = config("tiny", location)
    rng = torch.Generator().manual_seed(71)
    ids = torch.randint(0, 14, (2, 128), generator=rng)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[1, -4:] = True
    rows = (ids, *a.corruption(ids, mask, 49, decoder=c.decoder))
    teacher = torch.randn(2, 128, c.d_model, generator=rng, requires_grad=True)

    def trial(adapt):
        with torch.random.fork_rng(devices=[]), (place_basis("cpu") if adapt else nullcontext()):
            torch.manual_seed(42)
            m = a.build_model(c)
            basis = m.refiner.target_basis
            assert not basis.requires_grad
            stats = m(*rows, teacher=teacher, policy=(1, 32, 0))
            (stats[0].mean() / 128 + .05 * stats[1].mean() + .01 * stats[3].mean()).backward()
            assert teacher.grad is None
            grads = {k: v.grad for k, v in m.named_parameters() if v.requires_grad}
            assert all(v is not None and v.isfinite().all() for v in grads.values())
            assert any(v.abs().max() > 0 for k, v in grads.items() if k.startswith("refiner."))
            return basis, m.state_dict(), grads, torch.random.get_rng_state()

    torch.testing.assert_close(trial(True), trial(False), atol=0, rtol=0)


def test_narrow_target_and_remove_on_failure():
    with pytest.raises(ValueError, match="missing latent"):
        with place_basis("meta"):
            other = torch.nn.Module()
            other.register_buffer("target_basis", torch.ones(2, 4))
            assert other.target_basis.device.type == "cpu"
    with pytest.raises(ValueError, match="unexpected teacher"):
        with place_basis("meta"):
            a.build_model(config("tiny", "local"))
    assert a.build_model(config("tiny", "local")).refiner.target_basis.device.type == "cpu"

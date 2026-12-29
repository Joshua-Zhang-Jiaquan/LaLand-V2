import torch
from architecture.mass_audit import observe, sample, summary
from numerics.exclusion import measure


def test_masks_and_backprop_are_unchanged():
    state = torch.tensor(
        [[[[[0.0, -1.0], [0.0, 0.0]]], [[[1.0, 2.0], [1.0, 0.0]]]]], requires_grad=True
    )
    bg = torch.tensor([[0, 16]])
    checks = []
    with sample(checks):
        observe(state, torch.ones_like(state), bg)
    observe(state, state, bg)
    assert len(checks) == 1 and not checks[0].requires_grad
    result = summary(checks)
    assert result["coordinates"] == 2 and result["nonpositive"] == 1 and result["flagged"] == 1
    state.sum().backward()
    assert torch.equal(state.grad, torch.ones_like(state))


def test_sign_change_detected_in_real_subtraction():
    records = []
    with sample(records):
        result = measure("adversarial", 17)
    info = summary(records)
    assert info["flagged"] > 0
    if result["raw_mass"] < 0:
        assert info["nonpositive"] > 0
    with sample(records := []):
        measure("initial", 2)
    assert summary(records)["nonfinite"] == 0


def test_near_positive_and_nonfinite_are_accounted_separately():
    a = torch.tensor([[[[[2.0], [1e-9], [torch.nan], [torch.inf]]]]])
    rows = []
    with sample(rows):
        observe(a, torch.ones_like(a), torch.tensor([[16]]))
    report = summary(rows)
    assert report["nonfinite"] == 2
    assert report["nonpositive"] == 0
    assert report["flagged"] == 3
    assert summary([]) is None

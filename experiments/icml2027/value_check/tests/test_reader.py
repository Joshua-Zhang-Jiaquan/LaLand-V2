import pytest
import torch
from mass_replay.reader import Adaptive

from value_check.reader import ABSOLUTE, Guarded, ROUND, reasons
from value_check.stress import CUTS, signed


def example():
    previous = torch.zeros(1, 5, 2, 4, 3)
    previous[..., -1] = 2.0
    state = previous.clone()
    state[..., -1] = 1.0
    bank = torch.zeros(1, 5, 2, 48, 2)
    valid = torch.ones(1, 5, 48, dtype=torch.bool)
    tokens = torch.full((1, 5), 16)
    return state, previous, bank, valid, tokens


def test_alarm_boundary_and_distinct_sources():
    state, old, rv, valid, tokens = example()
    threshold = torch.tensor(ABSOLUTE / ROUND)
    below = threshold.nextafter(torch.tensor(0.0))
    # Exact boundary and immediately below. Exercise last head, slot and feature.
    old[:, 0, 1, -1, 1], old[:, 1, 1, -1, 1] = -threshold, -below
    rv[:, 2, 1, -1, 1], rv[:, 3, 1, -1, 1] = -threshold, -below
    state[:, 4, 1, -1, -1] = 2 / 16
    for x in state, old, rv:
        x.requires_grad_(True)
    mass, prior, selected = reasons(state, old, rv, valid, tokens)
    assert mass.tolist() == [[False, False, False, False, True]]
    assert prior.tolist() == [[True, False, False, False, False]]
    assert selected.tolist() == [[False, False, True, False, False]]
    assert all(not x.requires_grad for x in (mass, prior, selected))


def test_validity_mask_and_no_cross_head_leak():
    state, old, rv, valid, tokens = example()
    tokens[:, 0] = 0
    old[:, 0:2, ..., 0] = 1e9
    rv[:, :2] = 1e9
    valid[:, 1, 16:] = False
    rv[:, 2, :, :16] = 1e9
    rv[:, 3, :, 16:32] = 1e9
    valid[:, 3, 16:32] = False
    # The head with a potentially alarming value has no removed mass.
    rv[:, 4, 1] = 1e9
    state[:, 4, 1, :, -1] = 2.0
    assert not any(x.any() for x in reasons(state, old, rv, valid, tokens))


@pytest.mark.parametrize("index", [0, 1, 2])
def test_nonfinite_input_rejected(index):
    items = example()
    items[index].flatten()[0] = float("inf")
    with pytest.raises(ValueError, match="nonfinite"):
        reasons(*items)


@pytest.mark.parametrize("index", [0, 1, 2, 3, 4])
def test_dtype_rejected(index):
    items = list(example())
    items[index] = items[index].double()
    with pytest.raises(ValueError, match="one-row"):
        reasons(*items)


@pytest.mark.parametrize("cuts", CUTS)
def test_trigger_repairs_the_known_zero_value(cuts):
    row = signed("removed", 26, 1, cuts)
    assert row["denominator"] == row["target"] == 24
    assert row["values"] == {"mass": 0, "guard": 24, "positive": 24}
    assert row["flags"] == [False, True, True]


def test_guard_does_not_replace_the_original_engine():
    assert Adaptive.step.__globals__["flagged"].__name__ == "flagged"
    bank = Guarded()
    with pytest.raises(ValueError):
        bad = torch.zeros(1, 2, 1, 16, 2)
        bank.step(bad, bad, torch.zeros(1, 1, 2, dtype=torch.long))
    assert bank.last is None and bank.repairs == 0
    assert Adaptive.step.__globals__["flagged"].__name__ == "flagged"


def test_cancellation_inside_retained_history_with_zero_omitted_values():
    # Additional analytic example outside the 216 cases. At the 4-page cut the
    # retained FP32 numerator 2**33 + 8 rounds to 2**33. The next cut removes
    # that large signed term exactly. The selected pages 0, 6 are both zero.
    k = torch.zeros(1, 10, 1, 16, 2)
    v = torch.zeros_like(k)
    v[:, 1], v[:, 2], v[:, 4] = 2**30, 1, -(2**30)
    ids = torch.full((1, 5, 2), -1)
    ids[:, -1] = torch.tensor([0, 6])
    reader = Guarded()
    reader.step(k[:, :4], v[:, :4], ids[:, :2])
    state = reader.step(k[:, 4:], v[:, 4:], ids[:, 2:])[0]
    assert reader.repairs == 0
    exact = v[:, 1:6].double().sum(3).sum(1) / 2
    assert (exact == 8).all()
    assert (state[:, -1, ..., -1] == 40).all()
    assert (state[:, -1, ..., :-1] == 0).all()

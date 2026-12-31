"""A corrupted mass, a stale count and a repeated address should all fail the oracle."""

from types import SimpleNamespace

import pytest
import torch

from architecture.archive import Pages
from cycle_four_audit.exclusion import probe, verify


@pytest.mark.parametrize("arm", ["F2", "H2"])
def test_synthetic_bifurcation(arm):
    with torch.random.fork_rng(devices=[]):
        results = probe(arm, (1024, 4096))
    assert [r["gap"] for r in results] == [844, 3916]
    assert results[1]["carry_bytes"] > results[0]["carry_bytes"]
    assert all(r["relative_mass_error"] < 1e-5 for r in results)


def test_mass_exclusion_without_subtraction():
    # All-zero keys give the same 1/2 in each feature. The only retained page
    # has value 2, producing 16 in each numerator and 8 for mass.
    keys = torch.zeros(1, 4, 1, 16, 2)
    values = torch.ones_like(keys)
    values[:, 1] *= 2
    expected = torch.tensor([16.0, 16.0, 8.0]).expand(1, 1, 1, 4, 3)
    prefix = SimpleNamespace(
        keys=Pages(keys.split(2, dim=1)), values=Pages(values.split(2, dim=1)), full=expected
    )
    pages = torch.tensor([[[0, 2]]])
    bank = (expected, None, None, None, torch.tensor(16), None)
    assert verify(prefix, bank, pages)["relative_mass_error"] == 0
    with pytest.raises(ValueError, match="mass count"):
        verify(prefix, (*bank[:4], torch.tensor(15), None), pages)
    with pytest.raises(ValueError, match="mismatch"):
        verify(prefix, (expected + 1, *bank[1:]), pages)
    with pytest.raises(ValueError, match="exact pages"):
        verify(prefix, bank, torch.tensor([[[2, 2]]]))
    with pytest.raises(ValueError, match="mismatch"):
        verify(prefix, bank, torch.tensor([[[0, 1]]]))

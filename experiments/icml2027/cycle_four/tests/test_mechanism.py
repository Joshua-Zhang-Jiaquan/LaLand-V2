"""Verify the four combinations of latent and pointer-bias correction."""

import runpy
from pathlib import Path

import pytest
import torch

from cycle_four.model import make

host = runpy.run_path(
    str(
        Path(__file__).resolve().parents[4] / "scripts/icml2027-cycle-four-mechanism.py"
    )
)


@pytest.mark.parametrize("arm", ["F2", "H2"])
@torch.inference_mode()
def test_counterfactuals(arm):
    torch.manual_seed(42)
    m = make(arm, "tiny").eval()
    ids = torch.randint(96, (1, 10, 32))
    ids[:, -1, :8] = ids[:, 2, :8]
    rot = m.rotation(ids)

    def observe(**flags):
        p, b, pages, *_ = m.prepare(ids, rot, training_labels=False, diagnostics=flags)
        return p, b[5].bias, pages

    initial = observe(no_feedback=True)
    full = observe()
    assert not torch.equal(initial[0], full[0]) and not torch.equal(initial[1], full[1])
    for mode in host["MODES"]:
        with host["isolate"](m, mode):
            state, bias, pages = observe()
        assert torch.equal(
            state, full[0] if mode in ("live", "state_only") else initial[0]
        )
        assert torch.equal(
            bias, full[1] if mode in ("live", "bias_only") else initial[1]
        )
        assert torch.equal(pages, full[2])
    with pytest.raises(RuntimeError):
        with host["isolate"](m, "neither"):
            raise RuntimeError("interrupted evaluation")
    assert all(torch.equal(a, b) for a, b in zip(full, observe(), strict=True))

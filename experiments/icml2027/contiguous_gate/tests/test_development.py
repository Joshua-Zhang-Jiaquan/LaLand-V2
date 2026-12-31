from copy import deepcopy

import pytest
import torch

from contiguous_gate import reader, effects
from contiguous_gate.development import document
from cycle_four import model
from remote_cues import intervention, summary


def cases():
    x = torch.full((1, 272, 16), 90, dtype=torch.long)
    x[0, 255] = torch.arange(1, 17)
    x[0, 15, :8] = x[0, 255, :8]
    x[0, 257] = torch.arange(31, 47)
    x[0, 12, :8] = x[0, 257, -8:]
    x[0, 12, 8:12] = torch.arange(50, 54)
    return x.flatten(1)


@pytest.mark.parametrize("role", ["F1", "F2"])
@torch.inference_mode()
def test_gate_equals_prepared_counterfactual(role):
    torch.manual_seed(42)
    m = model.make(role, "tiny").eval()
    v = reader.view(m)
    x = cases()
    prior = summary.packed(*intervention.score(m, x))
    assert prior["group"][:2] == [2, 1]
    splice = effects.from_counterfactual(prior)
    assert document(m, v, x) == splice
    assert document(m, v, x, splice) == splice
    mismatch = deepcopy(splice)
    mismatch["first"][0][2][0] += 1.0e-5
    with pytest.raises(ValueError, match="frozen intervention"):
        document(m, v, x, mismatch)
    y = x.clone()
    y[:, -224:] = 65
    changed = document(m, v, y)
    assert changed["mean"][0] == splice["mean"][0]
    assert changed["group"][:2] == splice["group"][:2]
    assert changed["redirected"][:2] == splice["redirected"][:2]

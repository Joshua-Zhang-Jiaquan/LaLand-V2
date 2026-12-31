from copy import deepcopy

import pytest
import torch

from contiguous_gate import effects, reader as suffix
from contiguous_gate.tests.test_development import cases
from cued_gate import development as dev, reader
from cycle_four import model
from remote_cues import intervention, summary


@pytest.mark.parametrize("arm", ["F1", "F2"])
@torch.inference_mode()
def test_operational_parity_with_gate_and_counterfactual(arm):
    torch.manual_seed(52)
    net = model.make(arm, "tiny").eval()
    a, b = suffix.view(net), reader.view(net)
    x = cases()
    raw = summary.packed(*intervention.score(net, x))
    prior = effects.from_counterfactual(raw)
    row = dev.document(net, a, b, x)
    assert row == dev.document(net, a, b, x, prior)
    assert row["suffix"] == prior
    assert row["long_match"][:2] == [True, True]
    assert row["suffix"]["group"][:2] == [2, 1]
    assert row["cued"]["group"][:2] == [1, 1]
    assert row["cued"]["mean"][0][2] == raw["mean"][0][1]
    assert dev.comparison(row)["redirected"][:2] == [True, False]
    other = deepcopy(row)
    other["long_match"][0] = False
    with pytest.raises(ValueError):
        dev.verify(other, prior)
    bad = deepcopy(prior)
    bad["first"][0][2][1] += 1e-5
    with pytest.raises(ValueError):
        dev.document(net, a, b, x, bad)
    y = x.clone()
    y[:, -224:] = 13
    alternative = dev.document(net, a, b, y)
    assert alternative["cued"]["mean"][0] == row["cued"]["mean"][0]
    assert alternative["long_match"][:2] == row["long_match"][:2]
    if arm == "F2":
        s = dev.summarize([row] * (4 * 59))
        assert s["changed_documents"] == 236
        assert s["long_only"] >= 236
        assert s["long_matches"] >= 472
        assert s["suffix"]["redirected"] - s["cued"]["redirected"] == s["long_only"]


def test_eight_tokens_with_room_on_remote_page_only():
    x = torch.arange(4352).view(1, -1)
    p = x[:, 4096 - 16 : 4096]
    x[0, 7:15] = p[0, 2:10]
    pairs = torch.tensor([[[0, 1]]] * 8).permute(1, 0, 2)
    assert dev.classify(x, pairs)[1][0, 0]
    x[0, :16] = torch.arange(16)
    x[0, 8:16] = p[0, 2:10]
    assert not dev.classify(x, pairs)[1][0, 0]
    x[0, 16 * 20 : 16 * 20 + 8] = p[0, 2:10]
    pairs[0, 0, 0] = 20
    assert not dev.classify(x, pairs)[1][0, 0]

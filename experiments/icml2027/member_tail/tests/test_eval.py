import numpy as np
import pytest
import torch

from member_tail import run, score
from cued_gate.reader import view
from cycle_four.model import make


def test_payload_rejects_wrong_ordinal_and_width():
    item = run.pack(3, np.ones((4, 2, 256), dtype=np.float32), [True] * 8)
    assert run.unpack(3, item)[0].shape == (4, 2, 256)
    with pytest.raises(ValueError):
        run.unpack(2, item)
    with pytest.raises(ValueError):
        run.unpack(3, dict(item, values="MTIz"))


def test_generated_causal_addresses(monkeypatch):
    torch.manual_seed(42)
    monkeypatch.setattr(score, "WIDTH", 4608)
    net = make("F2", "tiny").eval()
    variant = view(net)
    x = torch.randint(0, 96, (1, 4608))
    x[:, 4336:4352] = x[:, 16:32]
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        values, redirected = score.score(net, variant, x)
    assert values.shape == (4, 2, 256) and len(redirected) == 8
    assert np.isfinite(values).all()

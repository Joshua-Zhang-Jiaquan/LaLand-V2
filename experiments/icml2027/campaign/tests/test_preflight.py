from types import SimpleNamespace
import torch
import pytest
from campaign import preflight


def test_only_frozen_independent_targets(monkeypatch):
    ids = torch.arange(64).reshape(1, 64)
    m = torch.nn.Embedding(101, 2)
    m.cfg = SimpleNamespace(d_model=2, text_vocab=101)
    monkeypatch.setattr(preflight, "extract_teacher", lambda m, x: m(x))
    with pytest.raises(ValueError, match="unfrozen"):
        preflight.check_teacher(m, ids)
    m.requires_grad_(False).eval()
    assert preflight.check_teacher(m, ids)["changed_second_block"]
    monkeypatch.setattr(preflight, "extract_teacher", lambda m, x: m(x) + m(x).sum(1, keepdim=True))
    with pytest.raises(ValueError, match="isolation"):
        preflight.check_teacher(m, ids)

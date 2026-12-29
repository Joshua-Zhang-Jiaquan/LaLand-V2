import numpy as np
import pytest
import torch

from chain_pointer.reader import read_prefix
from layout_diagnosis import audit
from layout_transfer.score import Readout


def samples():
    x = torch.arange(64).expand(3, -1).contiguous()
    idx = torch.tensor([[0, 2], [2, 0], [2, -1]])
    coef = torch.zeros(17, dtype=torch.float64)
    coef[0], coef[-1] = -.5, 1
    return x, idx, coef


def test_bit_and_empty_slot():
    x, idx, coef = samples()
    before = x.clone(), idx.clone(), coef.clone()
    actual = audit.policies(read_prefix(x, idx), coef)
    assert actual["observed"].tolist() == [False, True, False]
    assert actual["earlier"].tolist() == [False] * 3
    assert actual["later"].tolist() == [True, True, False]
    assert all(torch.equal(a,b) for a,b in zip((x,idx,coef),before,strict=True))


def test_zero_margin_does_not_expose_second_page():
    x, idx, coef = samples()
    result = audit.policies(read_prefix(x, idx), torch.zeros_like(coef))
    assert not any(u.any() for u in result.values())


@pytest.mark.parametrize("failure", ["size", "nonfinite", "dtype", "independent"])
def test_fail_on_protocol_change(failure, monkeypatch):
    x, idx, coef = samples()
    if failure == "size":
        coef = coef[:-1]
    if failure == "nonfinite":
        coef[-1] = float("nan")
    if failure == "dtype":
        coef = coef.float()
    if failure == "independent":
        monkeypatch.setattr(audit.audit, "independent_features", lambda p: np.zeros((3,16)))
    with pytest.raises(ValueError):
        audit.policies(read_prefix(x,idx),coef)


def test_only_support_changes():
    x, idx, coef = samples()
    ix = idx.numpy()
    foo = np.full((3,4), 42)
    bar = np.full((3,4), 30)
    both = Readout(ix.copy(), foo)
    mask = np.array([[1,0],[1,1],[1,0]],dtype=bool)
    selected = Readout(ix.copy(), np.where(mask[:,1,None],foo,bar), mask)
    fake = dict(protected_first=Readout(ix.copy(), bar), protected_both=both,
                protected_selected=selected)
    fn = audit.intervene(lambda data: fake, coef)
    out = fn(x.numpy())
    assert all(np.array_equal(r.pages,ix) for r in out.values())
    assert np.array_equal(out["observed"].address, selected.address)
    assert np.array_equal(out["earlier"].address, bar)
    assert np.array_equal(out["later"].address[:2], foo[:2])
    assert not out["later"].used[2,1]
    selected.address[0,0] = 6
    with pytest.raises(ValueError, match="unreconciled"):
        fn(x.numpy())
    selected.pages[0,0] = 1
    with pytest.raises(ValueError, match="changed page order"):
        fn(x.numpy())


def test_published_intervention_if_present():
    import json
    from pathlib import Path
    path = Path(__file__).resolve().parents[4] / "results/icml2027/screens"
    if not (path / "layout-order.json").exists():
        return
    original = json.loads((path / "layout-panel.json").read_bytes())
    other = json.loads((path / "layout-order.json").read_bytes())
    audit.reconcile(original, other)
    other["methods"]["observed"]["conditions"]["indirect"]["counts"]["full"] += 1
    with pytest.raises(ValueError, match="control changed"):
        audit.reconcile(original, other)

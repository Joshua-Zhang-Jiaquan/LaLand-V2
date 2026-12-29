import hashlib
import numpy as np
import pytest
import torch

from copy_calibration import fit as f, gate as g
from chain_dev import mix
from chain_pointer import receipts
from chain_transfer import selector


def fixture(n=100):
    gen = torch.Generator().manual_seed(72)
    x = torch.randint(0, 16, (n, 16), generator=gen)
    x[:, -1] %= 2
    top = torch.randint(0, 10, (n, 4), generator=gen)
    return g.Observations(x, top)


def test_features_and_integer_replay():
    class Reader:
        reader = receipts.synthetic_reader()
        coef = torch.zeros(17, dtype=torch.float64)
        address = mix.Frozen.address

    gen = np.random.default_rng(27)
    items = []
    for i in range(70):
        q = gen.integers(0, 10, size=16)
        bank = gen.integers(0, 10, size=(2, 16))
        if i % 2:
            bank[0, :8] = q[-8:]
        items.append((q, bank, np.array([3, 1])))
    a = g.observe(Reader(), items)
    assert torch.equal(a.features, selector.features(mix.collect(items)).long())
    w = g.coefficients(a.features, torch.arange(len(items)) % 2 == 1)
    assert len(w) == 17 and all(type(k) is int for k in w)
    s = g.scores(a, w)
    for i, row in enumerate(a.features.tolist()):
        expected = w[0] + sum(v * x for v, x in zip(w[1:], row, strict=True))
        assert s[i].item() == (expected if (a.top[i] >= 0).all() else g.FLOOR)


def test_fit_is_fixed_and_label_free_at_read():
    obs = fixture()
    y = obs.features[:, 0] > 6
    w = g.coefficients(obs.features, y)
    assert w == g.coefficients(obs.features, y)
    assert (g.decide(obs, w, 0) == y).float().mean() > 0.90
    with pytest.raises(ValueError):
        g.coefficients(obs.features, torch.ones_like(y))
    with pytest.raises(TypeError):
        g.decide(obs, w, 0, target=y)


def test_tie_and_incomplete():
    obs = fixture()
    obs.top[0, 2] = -1
    weights = [9] + [0] * 16
    assert g.decide(obs, weights, 8).sum() == 99
    assert not g.decide(obs, weights, 9).any()
    assert not g.decide(obs, weights, 10).any()
    with pytest.raises(ValueError):
        g.decide(obs, weights, -1)


@pytest.mark.parametrize("bad", [[], [1] * 16, [True] * 17, [10**18] * 17])
def test_invalid_gate(bad):
    with pytest.raises(ValueError):
        g.decide(fixture(), bad, 0)


def test_calibration_is_per_document():
    raw = torch.zeros((3072, 2, 8), dtype=torch.long)
    raw[0, 1] = 100
    raw[1, 0, 1] = 95
    raw[2, 0, 2] = 72
    raw[3:6, :, 1] = 72
    t = g.threshold(raw)
    assert t == 72
    stats = f.stats(raw, t)
    assert stats["active_documents"] == 2
    assert stats["by_length"]["4096"]["active_blocks"] == 1
    assert stats["by_length"]["16384"]["active_blocks"] == 8
    assert g.threshold(raw * 0 - 100) == 0
    assert g.threshold(raw * 0 + g.FLOOR) == 0
    with pytest.raises(ValueError):
        g.threshold(raw[:1024])


def test_input_validation():
    bad = fixture()
    bad.features[:, 15] = 2
    with pytest.raises(ValueError):
        g.checked(bad.features, bad.top)
    for packet, lens in [(f.CAL, (4096,)), (f.FIT, f.LENGTHS), (f.source._RELEASES[1], f.LENGTHS)]:
        with pytest.raises(ValueError):
            next(f.plain(None, packet, lens))
    with pytest.raises(ValueError):
        next(f.linked(None, f.CAL, None))


def test_no_early_audit_and_no_replacement(tmp_path):
    p = tmp_path / "fit.json"
    state = dict(
        provenance=f.identity(),
        fit=dict(
            linked=16384, plain=24576, linked_complete=12100, plain_complete=9800, positive=8000
        ),
        weights=[-1] + [1] * 16,
        threshold=0,
        calibration=f.stats(torch.zeros((3072, 2, 8), dtype=torch.long), 0),
    )
    pin = f.exclusive(p, state)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == pin
    assert f.load(p, pin) == state
    with pytest.raises(ValueError):
        f.exclusive(p, state)
    with pytest.raises(ValueError):
        f.load(p, "f" * 64)
    p.write_bytes(p.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        f.load(p, pin)


def test_invalid_fit_inventory(tmp_path):
    state = dict(
        provenance=f.identity(),
        fit=dict(
            linked=16384, plain=24576, linked_complete=15000, plain_complete=6000, positive=7000
        ),
        weights=[-1] + [1] * 16,
        threshold=0,
        calibration=f.stats(torch.zeros((3072, 2, 8), dtype=torch.long), 0),
    )
    assert f.validate(state) == state
    for change in [
        dict(fit={}),
        dict(calibration={"active_documents": 1}),
        dict(weights=[0] * 17),
        dict(weights=[1] * 17),
        dict(weights=[True] * 17),
        dict(threshold=-1),
        dict(threshold=1000000),
        dict(calibration=dict(state["calibration"], active_documents=2)),
        dict(calibration=dict(state["calibration"], documents=1)),
        dict(fit=dict(state["fit"], linked_complete=800)),
    ]:
        with pytest.raises(ValueError):
            f.validate(dict(state, **change))


def test_wrong_feature_implementation(monkeypatch):
    from chain_transfer import selector

    monkeypatch.setattr(selector, "__file__", __file__)
    with pytest.raises(ValueError, match="module"):
        f.identity()

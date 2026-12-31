"""No dataset, training or model weights required."""

from copy import deepcopy

import numpy as np
import pytest

from scope_mix import capture as c


def make(index):
    rng = np.random.default_rng(11)
    loss = rng.uniform(0.1, 2.8, size=(2, 18, 8, 32)).astype(np.float32)
    flags = rng.integers(2, size=(2, 7, 8)).astype(bool)
    raw = rng.uniform(0.1, 2.9, size=c.SHAPE)
    mask = flags[:, [2, 5]]
    raw[:, :, 1][~mask] = raw[:, :, 0][~mask]
    raw[:, 0, 2:] = loss[:, 4:6]
    raw[:, 1, 2:] = loss[:, 11:13]
    audit = dict(
        dense_positions=32,
        mutations_checked=1,
        verified_primary=True,
        probability_error=1e-14,
        norm_error=2e-15,
        nats_error=1e-8,
    )
    tests = [audit.copy() for _ in range(4)] if index in (0, 3) else []
    return (loss, flags, "a" * 64), c.encode(index, raw, mask, tests), raw


def test_authenticated_layout():
    for index in range(36):
        source, row, raw = make(index)
        result, changed, _ = c.decode(index, row, source)
        assert np.array_equal(raw, result)
        assert np.array_equal(changed, source[1][:, [2, 5]])
    assert len(c.implementation()) == 64


def test_rejects_tampering():
    source, row, raw = make(0)
    for key, value in (
        ("audits", []),
        ("index", False),
        ("likelihood", row["likelihood"][:-1]),
    ):
        with pytest.raises(ValueError):
            c.decode(0, {**row, key: value}, source)
    forged = deepcopy(row)
    forged["changed"][0][1][2] = not forged["changed"][0][1][2]
    with pytest.raises(ValueError):
        c.decode(0, forged, source)
    for key, val in (
        ("nats_error", 2e-5),
        ("probability_error", float("nan")),
        ("verified_primary", 1),
        ("mutations_checked", False),
        ("dense_positions", 0),
    ):
        forged = deepcopy(row)
        forged["audits"][0][key] = val
        with pytest.raises(ValueError):
            c.decode(0, forged, source)
    for i in range(4):
        modified = raw.copy()
        changed = source[1][:, [2, 5]]
        modified[:, :, i][~changed] += 0.1
        with pytest.raises(ValueError):
            c.decode(0, c.encode(0, modified, changed, row["audits"]), source)


def test_replay_requires_witnessed_prefix(tmp_path):
    from hashlib import sha256

    chain = sha256()
    for name, obj in zip(
        c.prior.FILES[:2], ({"record": "generated"}, make(0)[1]), strict=True
    ):
        file = tmp_path / name
        c.prior.parent.custody.emit(file, obj)
        assert c.prior.parent.custody.consume(chain, file) == obj
    witness = chain.hexdigest()
    assert len(c.prior.snapshot(tmp_path, witness, False)[0]) == 2
    for r, full in ((None, False), (witness, True), ("0" * 64, False)):
        with pytest.raises(ValueError):
            c.prior.snapshot(tmp_path, r, full)
    (tmp_path / c.prior.FILES[1]).write_bytes(b"{}")
    with pytest.raises(ValueError):
        c.prior.snapshot(tmp_path, witness, False)


def test_hashes_scope_implementation_and_lexical_lookup(monkeypatch, tmp_path):
    expected = c.implementation()
    for module in (c.scope_pages, c.scope_pages.lexical):
        with monkeypatch.context() as patch:
            stub = tmp_path / "altered.py"
            stub.write_text("raise RuntimeError()")
            patch.setattr(module, "__file__", str(stub))
            assert c.implementation() != expected

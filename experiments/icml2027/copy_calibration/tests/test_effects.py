import hashlib
import os
from copy import deepcopy

import numpy as np
import pytest
import torch

from chain_dev import mix
from chain_pointer import receipts
from copy_calibration import effects as e, review as r
from shared_dev.tests.test_audit import mock_generation, record


@pytest.mark.parametrize("accept", [True, False])
def test_switch_generation(accept):
    raw = mock_generation()
    z = e.generation(raw, raw, [accept] * 752)
    exact = z["linked"]["overall"]["metrics"]["exact"]
    assert exact["cells"]["calibrated"]["estimate"] == int(accept)
    assert exact["calibrated"]["minus_always"]["ci95"] == [int(accept) - 1] * 2
    assert exact["calibrated"]["minus_protected"]["estimate"] == int(accept)
    assert exact["calibrated"]["minus_lexical"]["estimate"] == int(accept)
    assert z["single"]["net"]["metrics"]["net_exact"]["cells"]["calibrated"]["estimate"] == int(
        accept
    )
    assert sum(x["accepted"] for x in z["tasks"].values()) == int(accept) * 512
    assert (
        sum(x["correct_address_skipped"] for x in z["conditions"].values()) == int(not accept) * 240
    )


def test_switch_mixed_and_identity():
    raw = mock_generation()
    subset = [i % 2 == 1 for i in range(752)]
    z = e.generation(raw, raw, subset)
    assert z["linked"]["overall"]["metrics"]["exact"]["cells"]["calibrated"]["estimate"] == 0.5
    assert z["linked"]["first_query"]["metrics"]["exact"]["cells"]["calibrated"]["estimate"] == 0
    for bad in [subset[:-1], [1] * 752, subset + [True]]:
        with pytest.raises(ValueError):
            e.generation(raw, raw, bad)
    bad = deepcopy(raw)
    bad["single"][-1]["identity"]["i"] = 100
    with pytest.raises(ValueError, match="input"):
        e.generation(raw, bad, subset)


def known():
    row = {k: v for k, v in record().items() if k not in ("work", "pairs")}
    mass = np.full((8, 4), 0.75)
    labels = np.zeros((8, 4), dtype=np.int64)
    top = labels.copy()
    top[:, 2:] = 1
    matched = np.where(labels == top, 0.5, 0.0)
    # The private per-token loss is one. Expose only document sums.
    delta = -np.log(1 - 0.5 * mass + 0.5 * matched * np.exp(1.0))
    miss = float(delta[:, 2:].sum())
    row.update(
        delta=float(delta.sum()),
        supported_delta=float(delta.sum()) - miss,
        miss_penalty=miss,
        address_supported=16,
        touched=32,
        mass=24.0,
        gold_mass=8.0,
        correct_top=16,
        wrong_top=16,
        mixed_nll=256.0 + float(delta.sum()),
    )
    return (
        dict(row, native_nll=240.0),
        row,
        mass,
        matched,
        top,
        labels,
        np.zeros(8, dtype=bool),
    ), delta


@pytest.mark.parametrize("count", [0, 1, 3, 8])
def test_document_bounds(count):
    args, delta = known()
    mask = np.arange(8) < count
    obs = e.document(*args, mask)
    assert (
        obs["touched"] == 4 * count
        and obs["supported"] == obs["wrong_top"] == obs["correct_top"] == 2 * count
    )
    assert obs["active_blocks"] == count
    for k, shift in (
        ("minus_protected", 0.0),
        ("minus_lexical", 16.0),
        ("minus_always", -delta.sum()),
        ("full_nll", 256.0),
    ):
        lo, hi = obs["effects"][k]
        target = (delta[mask].sum() + shift) / 256
        assert lo - 1e-10 <= target <= hi + 1e-10
        assert (lo == hi) == (count in (0, 8))


def test_invalid_document_and_trace():
    args, _ = known()
    with pytest.raises(ValueError, match="choice"):
        e.document(*args, np.ones(8))
    args[0]["suffix"] = "misordered"
    with pytest.raises(ValueError, match="pairing"):
        e.document(*args, np.ones(8, dtype=bool))
    with pytest.raises(ValueError):
        r.switches([])
    with pytest.raises(ValueError):
        r.natural(None, {}, {}, [])


def test_text_contrasts_use_opposite_endpoints_and_matched_indices():
    args, _ = known()
    group = e.document(*args, np.arange(8) < 1)
    rows = {k: [deepcopy(group) for _ in range(256)] for k in ("4096", "16384")}
    for i in range(256):
        rows["4096"][i]["effects"]["minus_protected"] = [float(i), float(i) + 3.0]
        rows["16384"][i]["effects"]["minus_protected"] = [float(i) + 1.0, float(i) + 2.0]
    z = e.natural(rows)
    change = z["short_minus_full"]["minus_protected"]
    assert change["lower"] == dict(mean=-2.0, interval95=[-2.0, -2.0])
    assert change["upper"] == dict(mean=2.0, interval95=[2.0, 2.0])
    assert (
        z["lengths"]["4096"]["affected_documents"]
        == z["lengths"]["4096"]["ambiguous_documents"]
        == 256
    )
    with pytest.raises(ValueError):
        e.natural(dict(rows, **{"4096": rows["4096"][:-1]}))


def test_recorder_independent_features(monkeypatch):
    class Reader:
        reader = receipts.synthetic_reader()
        coef = torch.zeros(17, dtype=torch.float64)
        address = mix.Frozen.address

    frozen = Reader()
    items = [(np.arange(16), np.arange(32).reshape(2, 16), np.array([2, 1]))]
    recorder = r.Recorder(frozen, dict(weights=[1] + [0] * 16, threshold=0))
    _, top, _ = recorder.address(items)
    expected = bool((top >= 0).all())
    assert r.switches(recorder.traces * 752) == [expected] * 752
    monkeypatch.setattr(r.independent, "independent_features", lambda pair: np.full((1, 16), -1))
    with pytest.raises(ValueError, match="feature"):
        recorder.address(items)


def test_external_pins_and_independent_paths(tmp_path, monkeypatch):
    p, q = tmp_path / "a", tmp_path / "b"
    p.write_bytes(b"{}")
    pin = hashlib.sha256(p.read_bytes()).hexdigest()
    assert r.pinned(p, pin) == {}
    with pytest.raises(ValueError):
        r.pinned(p, "f" * 64)
    os.link(p, q)
    with pytest.raises(ValueError, match="separately"):
        r.models(p, q, pin)
    q.unlink()
    q.write_bytes(p.read_bytes())
    monkeypatch.setattr(r.fit, "load", r.pinned)
    assert r.models(p, q, pin) == {}
    q.write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="unapproved"):
        r.models(p, q, pin)

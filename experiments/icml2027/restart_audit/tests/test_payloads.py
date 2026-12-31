"""Fixtures for ordinary checkpoint verification. No pickle or framework import."""

import json
import hashlib
from pathlib import Path
import pytest
from restart_audit import payloads as p


def files(root):
    base = p.folder(root, "F1")
    base.mkdir(parents=True, exist_ok=False)
    saved = base / "step-009856.pt"
    saved.write_bytes(b"synthetic checkpoint bytes")
    side = dict(
        step=9856,
        seed=42,
        world=8,
        recipe=dict(arm="F1", cycle=4),
        hours=9,
        tokens=5702935552,
        sha256=p.file_hash(saved),
    )
    saved.with_suffix(".json").write_text(json.dumps(side))
    dev = dict(
        split="development",
        world=8,
        span=65536,
        retrieve=False,
        constructed=[],
        causal=4.0,
        metrics=dict(long=dict(nll=4.0)),
        hours=9,
    )
    (base / "dev-9856.json").write_text(json.dumps(dev))
    return saved


def test_existing_bytes_take_priority_over_historical_record(tmp_path):
    f = files(tmp_path)
    a = p.inspect(tmp_path, "F1", 9856)
    assert p.inspect(tmp_path, "F1", 9856, a) == a
    assert a["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
    f.write_bytes(b"changed")
    with pytest.raises(ValueError, match="binary"):
        p.inspect(tmp_path, "F1", 9856, a)
    f.unlink()
    with pytest.raises(ValueError, match="missing"):
        p.inspect(tmp_path, "F1", 9856)
    assert p.inspect(tmp_path, "F1", 9856, a) == a
    with pytest.raises(ValueError, match="previous"):
        p.inspect(tmp_path, "F1", 9856, dict(a, sha256="0" * 64))
    f.symlink_to("unavailable")
    with pytest.raises(ValueError, match="missing"):
        p.inspect(tmp_path, "F1", 9856, a)


def test_different_metadata_records_do_not_join(tmp_path):
    f = files(tmp_path)
    s = f.with_suffix(".json")
    m = json.loads(s.read_bytes())
    s.write_text(json.dumps(dict(m, recipe=dict(arm="H2", cycle=4))))
    with pytest.raises(ValueError, match="wrong saved state"):
        p.inspect(tmp_path, "F1", 9856)
    s.write_text(json.dumps(m))
    d = f.parent / "dev-9856.json"
    d.write_text(json.dumps(dict(json.loads(d.read_bytes()), retrieve=True)))
    with pytest.raises(ValueError, match="unexpected panel"):
        p.inspect(tmp_path, "F1", 9856)
    for key, n in [
        ("FF", 9856),
        ("H2", 9728),
        ("F1", 9857),
        ("F2", 10882),
        ("F1", 11008),
    ]:
        with pytest.raises(ValueError):
            p.shape(key, n)


def test_restart_milestone_scope_and_timing():
    root = Path(p.__file__).parent
    obj = p.read(
        root / "checked-9984.json",
        "e39bee0f90fbd354f267d6fb189dc39909137c78f3d2e9a5624f2cda8bafc5b9",
    )
    assert obj["updates_saved"] == 3 * 2 * 128
    assert obj["readers"]["H2"] == []
    total = []
    for key in p.ARMS[:-1]:
        records = obj["readers"][key]
        for i, r in enumerate(records):
            v = r["receipt"]
            assert v["arm"] == key and v["step"] == 9856 + i * 128
            assert v["positions"] == p.TOKENS + (i + 1) * p.STRIDE * p.BATCH
            assert r["positions_per_second"] == pytest.approx(
                128 * p.BATCH / r["seconds"]
            )
            total.append(r["seconds"] / 450)
    assert sum(total) == pytest.approx(obj["optimizer_hours_saved"])
    for step, v in obj["pairs"].items():
        assert v["F2_vs_F1"]["ci95"][0] > 0 and v["F2_context"]["ci95"][0] < 0
        i = (int(step) - 9856) // 128
        scores = [obj["readers"][k][i]["receipt"]["nll"] for k in ("F1", "F2")]
        assert scores[0] - scores[1] == pytest.approx(v["F2_vs_F1"]["mean"])

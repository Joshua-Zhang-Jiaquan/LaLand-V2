from pathlib import Path

import pytest

from source_65 import run


def fake(step=8954):
    return {
        "step": step,
        "readers": {
            k: {"blocked": None, "reported_gate": True if step == 10882 else None}
            for k in run.parent.window.ARMS
        },
    }


def test_no_promotion_or_missing_probe_stops_admission(monkeypatch):
    assert run.admit(None, fake()) == {}
    for key, value in [
        ("blocked", 10882),
        ("reported_gate", None),
        ("reported_gate", False),
        ("reported_gate", 1),
    ]:
        trial = fake(10882)
        trial["readers"]["H2"][key] = value
        with pytest.raises(ValueError, match="not promoted"):
            run.admit(None, trial)
    monkeypatch.setattr(run.gates, "_file", lambda d, n: None)
    monkeypatch.setattr(run.gates, "read", lambda p: {})
    all_stages = []

    def replay(d, step, *, parent, **unused):
        all_stages.append(step)
        assert parent == {128: None, 8834: "128", 10882: "8834"}[step]
        return dict(
            arm=d.name.split("-")[-2].upper(),
            through=step,
            passed=None if step == 128 else True,
            chain=str(step),
            gates=[dict(step=step, probe_131072=probe)],
        )

    monkeypatch.setattr(run.gates, "audit", replay)
    probe = False
    with pytest.raises(ValueError, match="131K"):
        run.admit(Path("."), fake(10882))
    probe = True
    all_stages.clear()
    assert set(run.admit(Path("."), fake(10882))) == set(run.parent.window.ARMS)
    assert all_stages == [128, 8834, 10882] * 4

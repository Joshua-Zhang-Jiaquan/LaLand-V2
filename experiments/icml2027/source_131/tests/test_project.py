import pytest
from source_131 import project as p

CK = "b" * 64
CHAIN = "e" * 64


def profile():
    return dict(
        step=10882,
        seed=42,
        cap=65536,
        split="development",
        ticket=p.window.TICKET,
        readers={
            k: dict(checkpoint=CK, reported_gate=True, blocked=False)
            for k in p.window.ARMS
        },
        results=dict(private="omitted"),
    )


def test_projects_only_f2():
    x = profile()
    ref = p.subset(x)
    assert set(ref) == {"ticket", "step", "seed", "split", "cap", "readers"}
    assert set(ref["readers"]) == {"F2"}
    assert ref == p.subset(ref)
    x["readers"]["F1"]["reported_gate"] = False
    assert ref == p.subset(x)


@pytest.mark.parametrize(
    "k,v",
    [
        ("cap", 131072),
        ("seed", 43),
        ("seed", 42.0),
        ("step", 11002),
        ("ticket", CK),
        ("split", "train"),
        ("blocked", True),
        ("blocked", 0),
        ("reported_gate", False),
        ("reported_gate", 1),
        ("checkpoint", "unknown"),
    ],
)
def test_reject_changed(k, v):
    x = profile()
    if k in x:
        x[k] = v
    else:
        x["readers"]["F2"][k] = v
    with pytest.raises(ValueError):
        p.subset(x)


def test_admission(monkeypatch, tmp_path):
    ticket = {"panel": p.window.layout.PANEL, "version": p.window.campaign.VERSION}
    monkeypatch.setattr(p.window, "read", lambda f: ticket)
    monkeypatch.setattr(p.window, "_file", lambda root, name: root / name)
    monkeypatch.setattr(p.window, "commitment", lambda x: p.window.TICKET)
    monkeypatch.setattr(
        p.window, "take", lambda *args: (profile()["readers"]["F2"], {})
    )
    chains = {"F2": ["c" * 64, "d" * 64, CHAIN]}
    monkeypatch.setattr(p.run, "admit", lambda *args: chains)
    assert p.project(tmp_path, 10882, CK, CHAIN) == p.subset(profile())
    for ck, seal in ((CK, "f" * 64), ("a" * 64, CHAIN)):
        with pytest.raises(ValueError):
            p.project(tmp_path, 10882, ck, seal)
    chains["F2"].pop(0)
    with pytest.raises(ValueError):
        p.project(tmp_path, 10882, CK, CHAIN)

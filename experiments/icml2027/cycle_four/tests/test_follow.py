"""Exercise the host policy with no scheduler or checkpoint access."""

from pathlib import Path
import runpy

import pytest

from cycle_four import campaign as c


def environment():
    module = runpy.run_path(
        str(
            Path(__file__).resolve().parents[4]
            / "scripts/icml2027-cycle-four-follow.py"
        )
    )
    return module["supervise"].__globals__


def record(step, status="complete"):
    return dict(
        step=step,
        passed=status == "complete",
        status=status,
        width=c.config.STEPS[step - 1][1],
        positions=sum(c.POSITIONS[:step]),
        positions_per_second=320000,
        update_hours=1,
        scheduler_hours=2,
    )


def ledger():
    return dict(
        committed=0, charged_and_reserved=dict(screen=180, finalist=48, reserve=0)
    )


def test_budget():
    reserve = environment()["reservation"]
    records = {a: record(120) for a in c.ROSTER}
    snap = ledger()
    assert 360 < reserve(records, 8834, snap) < 450
    snap["committed"] = 8
    with pytest.raises(ValueError):
        reserve(records, 8834, snap)
    snap["committed"] = 0
    snap["charged_and_reserved"]["screen"] = 899
    with pytest.raises(ValueError):
        reserve(records, 8834, snap)
    with pytest.raises(ValueError):
        reserve({a: record(8834) for a in c.ROSTER}, 8954, snap)


def run(monkeypatch, through, submitted, *, fail=False):
    env = environment()
    rows = {a: record(120) for a in c.ROSTER}

    def submit(private, pilot, batch):
        arms, step = batch
        submitted.append(batch)
        if fail:
            raise TimeoutError
        for arm in arms:
            if arm == "H1" and step == 8834:
                rows[arm] = record(step, "held at development gate")
            elif arm == "F1" and step == 8834 and len(submitted) == 1:
                rows[arm] = record(8100, "paused at checkpoint")
            else:
                rows[arm] = record(step)

    monkeypatch.setattr(c, "check_calendar", lambda _: None)
    env.update(
        api=dict(proposal=lambda p, d, pin, arms, step, t: (arms, step), submit=submit),
        check=lambda *_: None,
        observe=lambda *_: ledger(),
        inspect=lambda p, d, arm, pin: rows[arm],
    )
    env["supervise"](None, None, 120, through)


def test_checked_progression(monkeypatch):
    submitted = []
    run(monkeypatch, 11778, submitted)
    assert submitted[:2] == [(list(c.ROSTER), 8834), (["F1"], 8834)]
    assert submitted[2:] == [(["F1", "F2", "H2"], step) for step in c.STOPS[2:]]


def test_observation_alone(monkeypatch):
    submitted = []
    run(monkeypatch, None, submitted)
    assert not submitted


def test_never_repeat_submission(monkeypatch):
    submitted = []
    with pytest.raises(TimeoutError):
        run(monkeypatch, 11778, submitted, fail=True)
    assert len(submitted) == 1


@pytest.mark.parametrize("arm", c.ROSTER)
def test_frozen_inventory(arm):
    import torch
    from cycle_four.model import make

    with torch.device("meta"):
        model = make(arm)
    assert sum(p.numel() for p in model.parameters()) == 200_693_283
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 200_526_883
    assert {
        n: p.numel() for n, p in model.named_parameters() if not p.requires_grad
    } == {"time.weight": 2560, "router.q.weight": 81920, "router.k.weight": 81920}

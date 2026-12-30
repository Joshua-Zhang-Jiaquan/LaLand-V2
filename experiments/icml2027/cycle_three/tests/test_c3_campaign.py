from dataclasses import asdict
import pytest
import torch
import torch._dynamo

from cycle_three import campaign as c, operator, train, worker
from cycle_two import campaign as second
from training.train import optimizer


@pytest.mark.parametrize("arm", c.ROSTER)
def test_schedules(arm):
    stages = [c.Recipe(**c.design(arm, n)) for n in (120, 512, 2048)]
    assert len({repr(x.fixed()) for x in stages}) == 1
    r = stages[0]
    spec = operator.spec_for(asdict(r), 30)
    assert worker.module(spec) == "cycle_three.train"
    assert r.pin_hours == [2.0, 6.0] and not r.teacher_sha256
    assert spec["phase"] == "screen" and r.cycle == 3
    assert operator.spec_for(asdict(stages[-1]), 180)["phase"] == "finalist"
    with torch.device("meta"):
        m = r.build()
        opt = optimizer(m, False)
        assert {id(p) for g in opt.param_groups for p in g["params"]} == {
            id(p) for p in m.parameters() if p.requires_grad
        }
        assert m.cfg.hierarchy == arm.startswith("H")
        assert m.cfg.rounds == (1 if arm in ("F1", "H1") else 2)
        assert m.cfg.alignment == (arm not in c.CONTROLS)
        assert (m.cfg.query_mode == "fixed") == (arm in ("FF", "HF"))
    with pytest.raises(ValueError):
        c.Recipe(**dict(asdict(r), cycle=2))


def test_bindings(monkeypatch):
    assert (
        train.runner().__wrapped__.__globals__["score"].__globals__["development_api"]
        is c.layout.development_api
    )
    assert operator.execute.__globals__["preflight"] is train.preflight
    monkeypatch.setattr(operator, "stage", lambda *args: args[-1])
    assert operator.command(["bash", "/x/ops/worker.sh", "w", "p", "d", "pin"]) == "pin"
    assert max(c.registry()["parameters"]["1b"].values()) <= 10**9
    assert c.identity("research") != second.identity("research")
    assert c.layout.PANEL != second.layout.PANEL
    assert c.endpoint.__globals__["layout"] is c.layout
    with pytest.raises(ValueError):
        c.design("HD", 120)

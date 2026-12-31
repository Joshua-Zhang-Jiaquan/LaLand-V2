import json

import pytest

from cycle_four import campaign as c
from cycle_four import operator
from ops import controller
from training.config import STEPS


def test_global_accounting():
    assert sum(controller.PHASE_HOURS.values()) == 7500
    assert controller.PHASE_HOURS["confirmation"] == 2400
    assert controller.PHASE_HOURS["transfer"] == 1600
    assert c.STOPS == (120, 8834, 8954, 10882, 11002, 11394, 11514, 11650, 11770, 11778)
    assert [sum(c.POSITIONS[:i]) for i in c.STOPS[1::2]] == [
        4631290880,
        6778774528,
        7852516352,
        8926258176,
        10000000000,
    ]
    assert STEPS[8833] == (0, 15936, 16)
    assert all(s in c.PINS for s in c.STOPS)


@pytest.mark.parametrize("arm", c.ROSTER)
def test_one_seed_only(arm, tmp_path):
    base = c.Recipe(**c.design(arm))
    for step in c.STOPS:
        cfg = c.design(arm, step)
        assert c.Recipe(**cfg).fixed() == base.fixed()
        spec = operator.spec_for(cfg, 40)
        assert c.validate(spec) == base.id
        operator.inventory(tmp_path, spec)
        with pytest.raises(ValueError):
            c.validate(dict(spec, minutes=2881))
        with pytest.raises(ValueError):
            c.validate(dict(spec, phase="confirmation"))
        assert operator.Controller().submit.__globals__["validate_spec"] is c.validate
    for changes in [dict(steps=512), dict(seed=43), dict(cycle=3), dict(pin_steps=[])]:
        with pytest.raises(ValueError):
            operator.spec_for(dict(c.design(arm), **changes), 40)


def test_no_early_scientific_decision():
    records = {
        arm: dict(
            step=11778, positions=c.TARGET, update_hours=124.9, scheduler_hours=200, passed=True
        )
        for arm in c.ROSTER
    }
    assert not c.decision(records)["ready_for_development_review"]
    for v in records.values():
        v["update_hours"] = 125
    assert c.decision(records)["ready_for_development_review"]
    assert not c.decision(records)["promotion"]
    records["F1"]["passed"] = False
    assert not c.decision(records)["ready_for_development_review"]
    records["F1"].update(passed=True, step=8834, positions=sum(c.POSITIONS[:8834]))
    assert not c.decision(records)["ready_for_development_review"]


def test_unique_updates():
    r = dict(
        stage=0,
        width=16384,
        batch=32,
        step=1,
        seconds=2,
        throughput=262144,
        objective=3.0,
        grad=1.0,
        peak_board_fraction=0.7,
    )
    assert c.counted_hours([r]) == 16 / 3600
    for rows in [[r, r], [dict(r, seconds=float("nan"))], [dict(r, throughput=1)]]:
        with pytest.raises(ValueError):
            c.counted_hours(rows)


def test_staging_integrity(tmp_path):
    private = tmp_path / "ledger-root"
    pilot = tmp_path / "shared" / "pilot"
    pilot.mkdir(parents=True)
    code = private / "release" / "frozen"
    code.mkdir(parents=True)
    (private / "results").mkdir()
    (code / "file").write_text("pass")
    (code / "files.sha256").write_text(controller.digest(code / "file") + "  file\n")
    work = private / "ledger" / c.design("F1")["id"] / "001"
    work.mkdir(parents=True)
    review = private / "locks" / c.VERSION / "ticket.json"
    review.parent.mkdir(parents=True)
    review.write_text("{}")
    m = dict(
        commit="frozen", iterative_review="ticket", release=controller.digest(code / "files.sha256")
    )
    for key, value in [("manifest", m), ("config", {}), ("spec", {})]:
        (work / (key + ".json")).write_text(json.dumps(value))
    args = [
        "bash",
        "/release/ops/worker.sh",
        str(work),
        str(private),
        str(pilot),
        controller.digest(work / "manifest.json"),
    ]
    cmd = operator.command(args)
    assert "cycle_four/worker.sh" in cmd
    worker = operator.shared(pilot)
    assert (
        private / "results" / work.parent.name
    ).resolve() == worker / "results" / work.parent.name
    assert (worker / "ledger" / work.parent.name / "001" / "manifest.json").read_bytes() == (
        work / "manifest.json"
    ).read_bytes()
    with pytest.raises(FileExistsError):
        operator.command(args)

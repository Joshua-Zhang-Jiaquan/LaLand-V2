from copy import deepcopy
import pytest

from evaluation.long_context import digest
from ops import controller as ops
from phase_d_parent import roster, replay
from phase_d_parent.tests.fakes import packet, pins


def test_six_fresh_parents_and_source(monkeypatch):
    doc = packet(monkeypatch)
    lock = roster.proposed(doc, **pins(doc))
    assert len(lock["approved"]) == 6
    assert lock["resource_envelope"]["initial_parent_gpu_hours"] == 240.0
    assert sum(lock["teacher_preparation"].values()) == 1.25
    for spec in lock["approved"]:
        assert ops.validate_spec(spec) == spec["id"]
        assert spec["config"]["steps"] == 8834
        assert spec["config"]["pin_hours"] == [1.0, 100.0]
        assert spec["config"]["pin_steps"] == [128, 512]
        assert spec["phase"] == "confirmation"
        assert ("latent" in spec["id"]) == (ops.train_module(spec) == "ops.latent_train")
    assert roster.verify(doc, lock, approved=digest(lock), **pins(doc)) == lock
    for mutate in (
        lambda d: d["approved"].pop(),
        lambda d: d["approved"][0]["config"].update(steps=11778),
        lambda d: d["approved"][0]["config"].update(pin_hours=[98.75]),
        lambda d: d.update(commit="0" * 64),
    ):
        other = deepcopy(lock)
        mutate(other)
        with pytest.raises(ValueError):
            roster.verify(doc, other, approved=digest(other), **pins(doc))


def test_reject_unregistered_inputs(monkeypatch):
    doc = packet(monkeypatch)
    for mutate in (
        lambda p: p["intent"].update(memory=digest("sealed")),
        lambda p: p["intent"]["runs"]["42"].update(order=digest("wrong")),
        lambda p: p["intent"]["runs"]["43"].update(control="s17-lexical-s42"),
        lambda p: p["intent"]["models"]["candidate"].update(rounds=4),
        lambda p: p["intent"].update(control=digest("not-nominated")),
        lambda p: p["nominees"]["shortlist"]["screens"].pop("s08-pointer-s42"),
        lambda p: p["nominees"]["results"]["s23-latent-s42"]["positions"].update(
            teacher_hours=3.0
        ),
        lambda p: p["nominees"]["results"]["s23-latent-s42"]["gpu_hours"].update(hours=10.0),
        lambda p: p["operations"].update(later_gpu_hours=2200.0),
        lambda p: p["anchor"].update(anchor="14-index"),
        lambda p: p["releases"].update(screen="f" * 64),
    ):
        bad = deepcopy(doc)
        mutate(bad)
        with pytest.raises(ValueError):
            roster.proposed(bad, **pins(bad))
    with pytest.raises(ValueError):
        roster.proposed(doc, registered="f" * 64, expected=digest(doc))


def fresh(lock):
    return dict(
        lock=digest(lock),
        spec=lock["approved"][0],
        confirmation_attempts=[],
        checkpoint=None,
        account=dict(
            committed=24, charged_and_reserved=dict.fromkeys(ops.PHASE_HOURS, 0.0), states={}
        ),
    )


def test_no_dispatch_overcommit(monkeypatch, tmp_path):
    doc = packet(monkeypatch)
    lock = roster.proposed(doc, **pins(doc))

    def check(w):
        return replay.admission(lock, doc["releases"], w, expected=digest(w), results=tmp_path)

    w = fresh(lock)
    assert check(w)["attempt"] == 1
    for mutate in (
        lambda a: a["account"].update(committed=25),
        lambda a: a["account"]["charged_and_reserved"].update(confirmation=600.0),
        lambda a: a["account"]["charged_and_reserved"].update(screen=-2.0),
        lambda a: a["account"]["states"].update(
            {w["spec"]["id"] + "/001": dict(status="job_running")}
        ),
        lambda a: a["spec"].update(minutes=1200),
    ):
        bad = deepcopy(w)
        mutate(bad)
        with pytest.raises(ValueError):
            check(bad)
    (tmp_path / w["spec"]["id"]).mkdir()
    with pytest.raises(ValueError, match="prior"):
        check(w)


def test_cli_external_only_and_manifest(monkeypatch, tmp_path, capsys):
    from hashlib import sha256
    import json
    import sys
    from phase_d_parent import __main__ as cli

    doc = packet(monkeypatch)
    proposal = tmp_path / "proposal.json"
    inputs = tmp_path / "registration.json"
    inputs.write_text(json.dumps(doc))
    common = [
        "--packet",
        str(inputs),
        "--registered",
        pins(doc)["registered"],
        "--expected",
        digest(doc),
    ]

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["phase_d_parent", *args, *common])
        cli.main()
        return json.loads(capsys.readouterr().out)

    pin = run("prepare", "--out", str(proposal))["proposal_sha256"]
    assert run("verify", "--lock", str(proposal), "--approved", pin)["verified"]
    with pytest.raises(ValueError, match="external"):
        run("prepare", "--out", str(tmp_path / "locks" / "confirmation.json"))
    # Even a newly hashed manifest cannot replace the frozen trainer.
    op = doc["operations"]
    op["manifest"] = op["manifest"].replace("/training/train.py", "/training/other.py")
    op["release_sha256"] = sha256(op["manifest"].encode()).hexdigest()
    with pytest.raises(ValueError, match="worker manifest"):
        roster.proposed(doc, **pins(doc))

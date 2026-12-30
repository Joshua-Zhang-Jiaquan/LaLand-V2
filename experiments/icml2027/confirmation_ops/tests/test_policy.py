"""Synthetic gate, cap, command and filesystem checks. No scheduler or GPU."""

import pytest

from campaign.matrix import catalog
from confirmation_training.gates import Stage
from long_training import contract as c
from ops import controller as ops
from confirmation_ops import policy as p, ledger, mission, worker
from confirmation_ops.__main__ import parser

H = c.digest(1)
B = c.digest(2)
NAME = "c21-local-s42"


def op(**updates):
    base = dict(
        protocol=p.PROTOCOL, run=NAME, approval=H, kind=p.TRAIN, prior=None, permit=B, minutes=120
    )
    return {**base, **updates}


def approval():
    return dict(protocol=p.PROTOCOL, commit="a" * 64, **{k: H for k in p.PINS})


def grant(width, *, stage_end=False):
    stage = Stage(width)
    return dict(
        width=width,
        run_id=NAME,
        start=stage.profile + 1 if stage_end else stage.first,
        until=stage.last if stage_end else stage.profile,
        checkpoint_sha256=None if width == 16384 and not stage_end else H,
        clearance_sha256=None if width == 16384 else B,
        qualification_sha256=H if stage_end else None,
    )


def prior(width, step, state, *, until=None):
    return dict(
        width=width,
        step=step,
        status=state,
        run_id=NAME,
        until=until or step,
        checkpoint_sha256=H,
        receipt_sha256=H if state == "profile" else B,
    )


def test_intent_and_identifiers():
    auth = approval()
    assert p.designation(auth, c.digest(auth)) == auth
    for label in catalog("17-lexical"):
        z = op(run=f"c{label}-s44")
        p.operation(z, c.digest(z), H)
        assert p.job(z)["config"]["seed"] == 44
    assert p.job(op())["phase"] == "confirmation"
    pre = op(kind=p.PREFLIGHT)
    assert p.job(pre)["phase"] == "evaluate" and p.job(pre)["id"] == "dev131-" + NAME
    with pytest.raises(ValueError):
        p.designation(auth, B)


@pytest.mark.parametrize(
    "update",
    [
        dict(prior=""),
        dict(kind="test"),
        dict(minutes=1),
        dict(kind=p.PREFLIGHT, minutes=121),
        dict(approval=B),
        dict(extra=1),
        dict(run="c17-test-s45"),
        dict(run="s21-local-s42"),
        dict(run="../x"),
        dict(minutes=True),
        dict(protocol="old"),
        dict(permit="bad"),
    ],
)
def test_malformed_design(update):
    value = op(**update)
    with pytest.raises(ValueError):
        p.operation(value, c.digest(value), H)


def test_complete_schedule_requires_intermediate_preflight():
    prev = None
    for width, bounds in p.STAGES.items():
        stage = Stage(width)
        assert bounds == (stage.first, stage.profile, stage.last)
        task = grant(width)
        if width == 131072:
            with pytest.raises(ValueError):
                p.transition(task, prev)
            p.observer(NAME, prev, dict(width=131072, checkpoint_sha256=H))
            prev = dict(prev, status="preflight_passed")
        p.transition(task, prev)
        prev = prior(width, stage.profile, "profile")
        node = grant(width, stage_end=True)
        p.transition(node, prev)
        prev = prior(width, stage.last, "preflight_required" if width == 65536 else "passed")


def test_restart_only_at_same_stage():
    before = prior(16384, 34, "paused", until=120)
    z = dict(grant(16384), start=35, checkpoint_sha256=H)
    p.transition(z, before)
    for change in (
        dict(until=119),
        dict(width=65536),
        dict(run_id="other"),
        dict(step=33),
        dict(status="blocked"),
        dict(checkpoint_sha256=B),
    ):
        with pytest.raises(ValueError):
            p.transition(z, {**before, **change})
    with pytest.raises(ValueError):
        p.transition(dict(z, until=8834), before)
    with pytest.raises(ValueError):
        p.transition(z, None)


@pytest.mark.parametrize(
    "field", ["start", "width", "until", "checkpoint_sha256", "qualification_sha256"]
)
def test_profile_is_mandatory(field):
    z = grant(16384, stage_end=True)
    prev = prior(16384, 120, "profile")
    z[field] = B if field.endswith("sha256") else 0
    with pytest.raises(ValueError):
        p.transition(z, prev)


def test_pins_are_canonical_and_indirect_paths_are_rejected(tmp_path):
    root = tmp_path / "locks/phase-d"
    pin = ledger.store(tmp_path, op())
    assert ledger.store(tmp_path, op()) == pin
    path, v = mission.record(root, pin)
    assert v == op()
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        mission.record(root, pin)
    other = tmp_path / "outside"
    other.mkdir()
    (root / "side").symlink_to(other)
    for x in (("side", "file"), ("../test",), ("/tmp",)):
        with pytest.raises(ValueError):
            mission.confined(root, *x)


def test_offline_smoke_command_and_dry_run(tmp_path, monkeypatch):
    pvt, pilot = tmp_path / "private", tmp_path / "pilot"
    (tmp_path / "hl-next16").mkdir()
    (tmp_path / "hl-next16/hold").touch()
    pvt.mkdir()
    pilot.mkdir()
    assert (
        not parser()
        .parse_args(["--private", str(pvt), "--pilot", str(pilot), "smoke", "--commit", H])
        .submit
    )
    args = mission.smoke_command(pvt, H)
    assert args[:7] == [
        "torchrun",
        "--standalone",
        "--nnodes=1",
        "--nproc-per-node=8",
        "--max-restarts=0",
        "--module",
        "confirmation_qualify",
    ]
    assert args[7] == "run" and "--data" not in args and "--teacher" not in args
    monkeypatch.setattr(ledger, "release", lambda *a, **kw: (tmp_path, H))
    money = {k: 0.0 for k in ops.PHASE_HOURS}
    live = dict(committed=24, states={}, charged_and_reserved=money)
    monkeypatch.setattr(ledger, "account", lambda *a, **kw: live)
    monkeypatch.setattr(ops, "q", lambda *a: pytest.fail("scheduler not allowed"))
    assert ledger.submit(pvt, pilot, {}, H)["dry_run"]
    assert not list(pvt.iterdir())
    live["committed"] = 32
    with pytest.raises(ValueError, match="GPU commitment"):
        ledger.submit(pvt, pilot, {}, H, dispatch=True)
    live["committed"] = 24
    money["diagnose"] = 499
    with pytest.raises(ValueError, match="phase budget"):
        ledger.submit(pvt, pilot, {}, H, dispatch=True)
    (pvt / "pause").touch()
    with pytest.raises(ValueError, match="paused"):
        ledger.submit(pvt, pilot, {}, H)
    (pvt / "pause").unlink()
    (tmp_path / "hl-next16/hold").unlink()
    with pytest.raises(ValueError, match="hold missing"):
        ledger.submit(pvt, pilot, {}, H)

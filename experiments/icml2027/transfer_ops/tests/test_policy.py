"""No scheduler, no measured hardware and no semantically meaningful scores."""

import os

import pytest

from confirmation_ops import policy
from long_training import contract as c
from ops import controller as ops
from transfer_ops import account, protocol as p
from transfer_ops.__main__ import parser

d = c.digest
RUN = "t23-latent-s45"


def base():
    return dict(
        protocol=p.VERSION,
        kind=p.PROFILE,
        commit=d("git"),
        release=d("release"),
        template=d({}),
        hardware=d("smoke"),
        allocation=d("prior"),
        calibration_permit=d("permit"),
    )


def profile():
    a = base()
    return dict(
        protocol=p.VERSION,
        approval=d(a),
        run=RUN,
        kind=p.PROFILE,
        slot="candidate-packed",
        minutes=45,
        prior=None,
        permit=a["calibration_permit"],
    )


def test_operator_can_never_supply_model_or_command():
    args = [
        "--private",
        "private",
        "--pilot",
        "pilot",
        "operation",
        "--commit",
        d("git"),
        "--authorization",
        d(base()),
        "--operation",
        d(profile()),
    ]
    assert not parser().parse_args(args).submit
    for extra in (["--sub"], ["--teacher", "other"], ["--command", "x"], ["--seed", "45"]):
        with pytest.raises(SystemExit):
            parser().parse_args(args + extra)


@pytest.mark.parametrize(
    "patch",
    [
        dict(release=d("other")),
        dict(protocol="paired-v1"),
        dict(kind="test"),
        dict(commit="abcd"),
        dict(hardware=None),
        dict(template=d("altered")),
        dict(ignore=True),
    ],
)
def test_immutable_designation(patch):
    a = base()
    assert p.designation(a, d(a), a["commit"], a["release"], {}) == a
    x = dict(a, **patch)
    with pytest.raises(ValueError):
        p.designation(x, d(x), a["commit"], a["release"], {})


@pytest.mark.parametrize(
    "patch",
    [
        dict(kind="train"),
        dict(approval=d("other")),
        dict(run="c17-lexical-s42"),
        dict(run="t17-lexical-s44"),
        dict(minutes=2881),
        dict(minutes=False),
        dict(slot="control-late"),
        dict(permit=d("no")),
        dict(unknown=True),
    ],
)
def test_only_seed45_calibration(patch):
    a, op = base(), profile()
    assert p.operation(op, d(op), d(a), a) == op
    x = dict(op, **patch)
    with pytest.raises(ValueError):
        p.operation(x, d(x), d(a), a)


def test_external_file_guards(tmp_path):
    vault = tmp_path / "locks/transfer"
    vault.mkdir(parents=True, mode=0o700)
    row = profile()
    pin = d(row)
    file = vault / (pin + ".json")
    file.write_bytes(c.canonical(row))
    file.chmod(0o600)
    assert p.pinned(tmp_path, pin) == row
    file.chmod(0o640)
    with pytest.raises(ValueError):
        p.pinned(tmp_path, pin)
    file.chmod(0o600)
    other = tmp_path / "other"
    os.link(file, other)
    with pytest.raises(ValueError):
        p.pinned(tmp_path, pin)
    file.unlink()
    file.symlink_to(other)
    with pytest.raises(ValueError):
        p.pinned(tmp_path, pin)
    file.unlink()
    file.write_bytes(c.canonical(dict(row, minutes=30)))
    file.chmod(0o600)
    with pytest.raises(ValueError):
        p.pinned(tmp_path, pin)


def test_budget_checks_queued_and_total_bills():
    funds = dict.fromkeys(ops.PHASE_HOURS, 0.0)
    state = dict(charged_and_reserved=funds, committed=24)
    funds["transfer"] = 1592.0
    assert account.balance(state, 60) == 8
    for bad in (
        dict(state, committed=25),
        dict(state, committed=-1),
        dict(state, charged_and_reserved=dict(funds, transfer=1592.01)),
        dict(state, charged_and_reserved=dict(funds, reserve=-1)),
        dict(state, charged_and_reserved=dict(funds, diagnose=float("nan"))),
    ):
        with pytest.raises(ValueError):
            account.balance(bad, 60)
    for value in (None, -1, True, 0, "0.5"):
        with pytest.raises(ValueError):
            account.duration(dict(status="job_succeeded", running_time_ms=value))


def test_required_observer_and_protected_pause():
    g = dict(
        width=131072,
        start=10883,
        until=11002,
        run_id=RUN,
        checkpoint_sha256=d("ck"),
        qualification_sha256=None,
        clearance_sha256=d("131"),
    )
    prior = dict(
        status="preflight_passed",
        step=10882,
        run_id=RUN,
        checkpoint_sha256=d("ck"),
        width=65536,
        receipt_sha256=d("131"),
    )
    p.resume(g, prior)
    for changed in (
        dict(prior, status="passed"),
        dict(prior, status="preflight_required"),
        dict(prior, width=16384),
        dict(prior, checkpoint_sha256=d("other")),
    ):
        with pytest.raises(ValueError):
            p.resume(g, changed)
    policy.observer(
        RUN,
        dict(prior, status="preflight_required"),
        dict(width=131072, checkpoint_sha256=d("ck")),
    )
    prior.update(status="paused", step=10907, width=131072, until=11002)
    p.resume(dict(g, start=10908), prior)
    with pytest.raises(ValueError):
        p.resume(dict(g, start=10908, until=11394, qualification_sha256=d("changed")), prior)

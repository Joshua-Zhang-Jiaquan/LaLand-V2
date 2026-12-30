"""A synthetic designation and an inert scheduler. No model or data access."""

import shlex
import sys
from types import SimpleNamespace

import pytest
from dispatch_guard import admission as guard
from ops import controller as ops

from confirmation_ops import __main__ as cli
from confirmation_ops import cohort, ledger, mission, policy, worker
from .test_ledger import B, H, fake_response, mock_setup
from .test_policy import grant

A, OTHER = "c21-local-s42", "c17-lexical-s43"


def setup(root, mp):
    private, pilot, template = mock_setup(root, mp)
    (private / "ledger").mkdir()
    wheel = root / "runtime/wheels" / ops.TOKENIZERS
    wheel.parent.mkdir(parents=True)
    wheel.write_bytes(b"synthetic")
    mp.setattr(ops, "TOKENIZER_WHEEL", ops.digest(wheel))
    approved = [
        dict(id=f"c{label}-s{seed}", minutes=minutes, config=dict(seed=seed))
        for label, minutes in (("21-local", 90), ("17-lexical", 120))
        for seed in (42, 43, 44)
    ]
    lock = dict(
        approved=approved,
        owners={s["id"]: {} for s in approved},
        commit=H,
        release_sha256=B,
        trainer="confirmation_training",
        resource_envelope=dict(later_gpu_hours=100),
    )
    pin = ledger.store(private, lock)
    packet = ledger.store(private, {"synthetic": True})
    claim = dict(
        protocol=policy.PROTOCOL,
        commit=H,
        release=B,
        hardware=H,
        endorsement=B,
        approved=pin,
        registration=packet,
        registered=H,
    )
    first = ledger.store(private, claim)
    second = ledger.store(private, dict(claim, hardware=B))

    class Registration:
        def __init__(self, obj, value, registered, expected, approved):
            assert obj == {"synthetic": True} and value == lock and approved == pin
            self.lock = value

        def verify(self):
            return self

        def run(self, name):
            spec = next(s for s in self.lock["approved"] if s["id"] == name)
            return SimpleNamespace(
                name=name,
                registration=self,
                spec=spec,
                release=B,
                recipe=SimpleNamespace(seed=spec["config"]["seed"], teacher_sha256=None),
            )

    mp.setattr(mission, "hardware", lambda *args: None)
    mp.setattr(mission.provenance, "bound", lambda *args: None)
    mp.setattr(ledger.provenance, "witness", lambda *args: None)
    mp.setattr(mission.registration, "Registration", Registration)
    mp.setattr(mission.admission, "verify", lambda *args: None)

    def operation(name=A, auth=first, minutes=90, width=16384, observer=False):
        permit = dict(grant(width), approved=pin, release_sha256=B, run_id=name)
        if observer:
            permit.update(width=131072, step=10882)
        op = dict(
            protocol=policy.PROTOCOL,
            approval=auth,
            run=name,
            minutes=minutes,
            kind=policy.PREFLIGHT if observer else policy.TRAIN,
            permit=ledger.store(private, permit),
            prior=H if observer else None,
        )
        return dict(authorization=auth, pin=ledger.store(private, op))

    return SimpleNamespace(
        private=private,
        submit=lambda **kw: ledger.submit(private, pilot, template, H, **kw),
        pilot=pilot,
        first=first,
        second=second,
        operation=operation,
        marker=private / "locks/phase-d/active.json",
    )


def tree(root):
    return {p: ops.digest(p) if p.is_file() else None for p in root.rglob("*")}


def test_active_cohort_before_first_attempt_and_other_name(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    first = z.operation()
    before = tree(z.private)
    assert z.submit(**first)["dry_run"] and tree(z.private) == before
    original = ops.save

    def write(path, *args):
        if path == z.marker:
            assert not (z.private / "ledger" / A).exists()
        if path.name == "spec.json":
            assert ops.read(z.marker)["approval"] == z.first
        original(path, *args)

    monkeypatch.setattr(ops, "save", write)
    calls = fake_response(monkeypatch)
    z.submit(**first, dispatch=True)
    assert z.submit(**z.operation(OTHER, minutes=120))["dry_run"]
    with pytest.raises(ValueError, match="active confirmation"):
        z.submit(**z.operation(OTHER, z.second), dispatch=True)
    command = shlex.split(calls[0]["command"])
    work = z.private / "ledger" / A / "001"
    assert worker.verify(work, z.private, z.pilot, command[-1])[1]["id"] == A
    z.marker.unlink()
    with pytest.raises(ValueError, match="missing active"):
        worker.verify(work, z.private, z.pilot, command[-1])
    with pytest.raises(ValueError, match="unbound"):
        z.submit(**z.operation(OTHER))
    assert len(calls) == 1


def test_role_runtime_cannot_override_registration(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="duration"):
        z.submit(**z.operation(minutes=91), dispatch=True)
    assert not z.marker.exists() and not list((z.private / "ledger").iterdir())
    assert z.submit(**z.operation(OTHER, minutes=120))["minutes"] == 120
    assert not z.marker.exists()


def test_sibling_request_and_observer_cannot_change_identity(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    fake_response(monkeypatch)
    z.submit(**z.operation(), dispatch=True)
    sibling = z.operation(OTHER)
    req = z.private / "ledger" / A / "001/request.json"
    initial = ops.read(req)
    ops.save(req, dict(initial, max_running_time_ms="9990000"))
    with pytest.raises(ValueError, match="changed paired"):
        z.submit(**sibling)
    ops.save(req, initial)
    other = z.operation(A, observer=True)
    vault = z.private / "locks/phase-d"
    _, op = mission.record(vault, other["pin"])
    spec = policy.job(op)
    root = z.private / "ledger" / spec["id"] / "001"
    root.mkdir(parents=True)
    ops.save(root / "spec.json", spec)
    manifest = dict(
        approval=z.first,
        commit=H,
        release=B,
        phase="evaluate",
        operation=other["pin"],
        name=spec["id"] + "/001",
        spec=ops.digest(root / "spec.json"),
    )
    ops.save(root / "manifest.json", manifest)
    ops.save(root / "request.json", dict(initial, name=f"laland-v2-ic27-{spec['id']}-001"))
    assert z.submit(**sibling)["dry_run"]
    ops.save(root / "manifest.json", dict(manifest, approval=z.second))
    with pytest.raises(ValueError, match="mixed confirmation"):
        z.submit(**sibling)
    ops.save(root / "manifest.json", manifest)
    ops.save(root / "spec.json", dict(spec, id="dev131-" + OTHER))
    with pytest.raises(ValueError, match="changed paired"):
        z.submit(**sibling)


def test_remaining_reservations_and_rejected_dispatch(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    funds = dict.fromkeys(ops.PHASE_HOURS, 0.0)
    snap = dict(committed=0, states={}, charged_and_reserved=funds)
    monkeypatch.setattr(ledger, "account", lambda *args, **kwargs: snap)
    # The six parent reservations use 84 hours and later stages reserve 100.
    funds["confirmation"] = 2216.0
    assert z.submit(**z.operation())["dry_run"]
    funds["confirmation"] += 0.01
    with pytest.raises(ValueError, match="remaining confirmation"):
        z.submit(**z.operation(), dispatch=True)
    assert not z.marker.exists()
    plan = dict(kind="later", unstarted=0, later=100, prior={"run/001": 120})
    snap["states"]["run/001"] = dict(status="job_running", hours=0)
    funds["confirmation"] = 2316
    cohort.reserve(plan, snap, dict(minutes=60))
    # Once closed, only the actual charge counts toward later-stage work.
    snap["states"]["run/001"] = dict(status="job_succeeded", id="done")
    snap["settled"] = {"done": 12}
    funds["confirmation"] = 2312
    cohort.reserve(plan, snap, dict(minutes=60))
    funds["confirmation"] += 0.1
    with pytest.raises(ValueError, match="remaining confirmation"):
        cohort.reserve(plan, snap, dict(minutes=60))


def test_preview_reads_live_commitments_without_writes(tmp_path, monkeypatch):
    private, pilot = tmp_path / "private", tmp_path / "pilot"
    pilot.mkdir()
    work = private / "ledger/old/001"
    work.mkdir(parents=True)
    ops.save(work / "request.json", {})
    ops.save(work / "manifest.json", dict(name="old/001", phase="diagnose"))
    ops.save(work / "receipt.json", dict(job_id="done"))
    monkeypatch.setattr(ops, "verify", lambda *args: None)
    peer = dict(
        job_id="peer", project_id=ops.PROJECT, name="other", gpu_count=8, status="job_restarting"
    )

    def query(method, params):
        if method == "ListJobs":
            assert "job_restarting" in params["status_list"]
            return dict(total=1, jobs=[peer])
        assert method == "GetJob" and params == dict(job_id="done")
        return dict(job_id="done", status="job_succeeded", running_time_ms=60000)

    monkeypatch.setattr(ops, "q", query)
    before = tree(tmp_path)
    with pytest.raises(ValueError, match="guard"):
        ledger.account(private, {}, pilot, dispatch=True)
    with guard.installed(private, persist=False):
        result = ledger.account(private, dict(workspace_id="fake"), pilot, dispatch=False)
    assert result["committed"] == 8 and tree(tmp_path) == before
    assert result["settled"] == {"done": 8 / 60}


def test_first_timeout_keeps_cohort_and_rejects_foreign_retry(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    calls = []

    def timeout(method, params):
        assert method == "CreateJob" and ops.read(z.marker)["approval"] == z.first
        calls.append(method)
        raise TimeoutError

    monkeypatch.setattr(ops, "q", timeout)
    with pytest.raises(TimeoutError):
        z.submit(**z.operation(), dispatch=True)
    with pytest.raises(ValueError, match="active confirmation"):
        z.submit(**z.operation(OTHER, z.second), dispatch=True)
    assert calls == ["CreateJob"] and ops.read(z.marker)["approval"] == z.first


@pytest.mark.parametrize("prefix", ["", "dev131-"])
def test_untracked_live_sibling(tmp_path, monkeypatch, prefix):
    rid = prefix + OTHER
    peer = dict(
        job_id="external",
        project_id=ops.PROJECT,
        gpu_count=8,
        name=f"laland-v2-ic27-{rid}-001",
        status="job_restarting",
    )

    def query(method, params):
        assert method == "ListJobs"
        return dict(total=1, jobs=[peer])

    monkeypatch.setattr(ops, "q", query)
    with guard.installed(tmp_path, persist=False):
        with pytest.raises(ValueError, match="untracked active"):
            ledger.account(tmp_path, dict(workspace_id="fake"), tmp_path, dispatch=False)
    assert not any(tmp_path.iterdir())
    cohort.live(
        dict(states={rid + "/001": dict(id="external", status="job_running")}),
        {"external": rid + "-001"},
    )


def test_cli_stage_and_guard_directions(tmp_path, monkeypatch, capsys):
    account = ledger.account
    private, pilot, template = mock_setup(tmp_path, monkeypatch)
    (private / "ledger").mkdir()
    monkeypatch.setattr(ledger, "account", account)
    monkeypatch.setattr(cli, "os", SimpleNamespace(umask=lambda _flags: None))
    ops.save(pilot / "request-003.json", template)
    ops.save(pilot / "receipt-003.json", dict(Result=dict(job_id="pilot")))
    monkeypatch.setattr(ops, "validate_template", lambda *args: None)
    calls = []

    def query(method, params):
        calls.append(method)
        if method == "ListJobs":
            assert "job_restarting" in params["status_list"]
            return dict(total=0, jobs=[])
        assert method == "GetJob" and params == dict(job_id="pilot")
        return dict(job_id="pilot", status="job_succeeded", running_time_ms=12345)

    monkeypatch.setattr(ops, "q", query)
    versions = []

    def source(root, commit, **kw):
        assert root == private and commit == H
        versions.append(kw)
        return ops.REPO, B

    monkeypatch.setattr(ledger, "release", source)

    def invoke(*parts):
        monkeypatch.setattr(
            sys,
            "argv",
            ["confirmation_ops", "--private", str(private), "--pilot", str(pilot), *parts],
        )
        cli.main()

    cmd = ("smoke", "--commit", H)
    with pytest.raises(ValueError, match="dispatch_guard"):
        invoke(*cmd, "--submit")
    with pytest.raises(ValueError, match="dispatch_guard"):
        invoke("inspect", "--run", A, "--attempt", "001")
    with guard.installed(private):
        with pytest.raises(ValueError, match="read-only"):
            invoke(*cmd)
    invoke("stage", "--commit", H)
    assert (
        not calls
        and versions == [dict(prepare=True, published=True)]
        and (private / "dispatch.lock").is_file()
    )
    before = tree(tmp_path)
    invoke(*cmd)
    assert tree(tmp_path) == before and versions[-1] == dict(published=True)
    assert calls == ["GetJob", "ListJobs", "GetJob"]
    assert '"dry_run": true' in capsys.readouterr().out


def test_observer_membership_and_later_role(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    request = z.operation(OTHER, observer=True)
    task = mission.Mission.load(z.private, z.first, request["pin"], H, B)
    operation, permit = task.operation, task.permit
    limits = {OTHER: 120}
    approved = task.approval["approved"]
    assert cohort.duration(operation, permit, limits, approved, B) == "observer"
    with pytest.raises(ValueError, match="roster"):
        cohort.duration(operation, permit, {A: 120}, approved, B)
    for value in (dict(step=10881), dict(width=65536), dict(release_sha256=H)):
        with pytest.raises(ValueError, match="observer"):
            cohort.duration(operation, {**permit, **value}, limits, approved, B)
    resumed = dict(operation, kind=policy.TRAIN, minutes=200)
    assert cohort.duration(resumed, dict(permit, width=65536), limits, approved, B) == "later"
    with pytest.raises(ValueError, match="duration"):
        cohort.duration(resumed, dict(permit, width=16384), limits, approved, B)


@pytest.mark.parametrize("bad", [None, True, -1, 0, "0", "100.5"])
def test_bad_closed_charge_cannot_grant_a_free_run(tmp_path, monkeypatch, bad):
    ops.save(tmp_path / "receipt-001.json", dict(Result=dict(job_id="sim")))

    def query(method, params):
        if method == "ListJobs":
            return dict(total=0, jobs=[])
        assert method == "GetJob"
        return dict(job_id="sim", status="job_succeeded", running_time_ms=bad)

    monkeypatch.setattr(ops, "q", query)
    with guard.installed(tmp_path, persist=False):
        with pytest.raises(ValueError, match="scheduler duration"):
            ledger.account(tmp_path, dict(workspace_id="fake"), tmp_path, dispatch=False)


def test_review_is_mandatory_before_first_marker(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    lease = object()
    seen = []

    def block(task, pilot, locked):
        assert locked is lease and pilot == z.pilot and task.private == z.private
        seen.append(locked)
        raise ValueError("unverified development evidence")

    monkeypatch.setattr(ledger.provenance, "witness", block)
    grant = z.operation()
    before = tree(tmp_path)
    for dispatch in (False, True):
        with pytest.raises(ValueError, match="unverified development evidence"):
            z.submit(**grant, dispatch=dispatch, lease=lease)
    assert seen == [lease, lease] and not z.marker.exists() and tree(tmp_path) == before

from copy import deepcopy
import fcntl
import pytest

from evaluation.long_context import digest
from finalist_worker import contract as worker
from phase_c_handoff import contract, operator, replay
from phase_c_handoff.__main__ import main
from ops import controller as ops
from . import fakes


def launch(z):
    result = operator.execute(**z.arguments)
    assert not result["dispatched"] and not result["reviewed"] and not result["scheduler_checked"]
    assert not z.calls
    operation = fakes.publish(z, result["operation"])
    params = dict(z.arguments, operation=operation)
    note = operator.execute(**params)
    assert note["reviewed"] and not note["dispatched"] and not z.calls
    job = operator.execute(**params, dispatch_job=True)
    assert job["dispatched"] and job["scheduler_checked"]
    assert z.calls.count("CreateJob") == 1
    fakes.source.close(z.private / "ledger" / z.id / "001", job["allocation"]["job"])
    z.calls.clear()
    return params


def test_end_to_end(tmp_path, monkeypatch):
    z = fakes.setup(tmp_path, monkeypatch)
    args = launch(z)
    with pytest.raises(ValueError):
        operator.execute(**args, dispatch_job=True)
    receipt = fakes.measure(z)
    packet = operator.execute(**args, receipt=receipt)
    assert packet["consistent"] and "outcome" not in packet
    assert all(v["max_abs_nll"] == 0 for v in packet["terminal"].values())
    assert packet["allocation"]["scheduler_h100_hours"] == 6
    assert packet["evidence_sha256"] == digest(
        {k: v for k, v in packet.items() if k not in ("status", "evidence_sha256")}
    )
    assert packet["evidence_sha256"] != packet["bridge_sha256"]
    result = operator.execute(**args, receipt=receipt, evidence=packet["evidence_sha256"])
    assert result["outcome"]["selection"]["matched_hours"]
    assert result["outcome"]["review_required"] and not z.calls
    for k in z.names:
        assert result["outcome"]["timelines"][k]["published"] == z.terminal[k]["match"]["published"]
    with pytest.raises(ValueError):
        operator.execute(**args, receipt=receipt, evidence=digest("changed"))
    with pytest.raises(ValueError):
        operator.execute(**args, receipt=digest("changed"))


def test_wrong_operation_or_ledger(tmp_path, monkeypatch):
    z = fakes.setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        operator.execute(**z.arguments, dispatch_job=True)
    with (z.private / "dispatch.lock").open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            operator.execute(**z.arguments)
    op = operator.execute(**z.arguments)["operation"]
    pin = fakes.publish(z, dict(op, attempt="002"))
    with pytest.raises(ValueError, match="stale"):
        operator.execute(**z.arguments, operation=pin, dispatch_job=True)
    with pytest.raises(ValueError, match="stale"):
        operator.execute(**z.arguments, operation=fakes.publish(z, None), dispatch_job=True)
    assert not z.calls
    args = launch(z)
    (z.private / "results" / z.id).mkdir()
    manifest = z.private / "ledger" / z.id / "001" / "manifest.json"
    data = ops.read(manifest)
    data["before"] = 32
    fakes.source.save(manifest, data)
    with pytest.raises(ValueError, match="lineage"):
        operator.execute(**args, receipt=digest("fiction"))
    assert not z.calls


def test_hold_and_disclose_drift(tmp_path, monkeypatch):
    z = fakes.setup(tmp_path, monkeypatch)
    args = launch(z)
    pin = fakes.measure(z, shift=True)
    result = operator.execute(**args, receipt=pin, evidence=digest("forbidden"))
    assert not result["consistent"] and result["status"] == "hold_for_reconciliation"
    assert result["terminal"][z.names[0]]["max_abs_nll"] > contract.TOL
    assert "outcome" not in result and "evidence_sha256" not in result
    charge = z.private / "ledger" / z.id / "001" / "closed.json"
    fakes.source.save(charge, dict(ops.read(charge), running_time_ms=1))
    with pytest.raises(ValueError, match="interval exceeds"):
        operator.execute(**args, receipt=pin)
    assert not z.calls


def test_snapshot_and_panel_changes(tmp_path, monkeypatch):
    z = fakes.setup(tmp_path, monkeypatch)
    key = z.names[0]
    for pin in ("report", "evidence"):
        bad = deepcopy(z.ticket)
        bad["terminals"][key][pin] = digest("other")
        with pytest.raises(ValueError):
            operator.execute(
                **dict(z.arguments, review=fakes.publish(z, bad)),
                dispatch_job=True,
                operation=fakes.publish(z, {"attempt": "001"}),
            )
    # Mutating the training example identities cannot be hidden behind unchanged metrics.
    path = z.private / "results" / key / "dev-2048.json"
    value = ops.read(path)
    value["trials"][0]["source"] = digest("other")
    fakes.source.save(path, value)
    with pytest.raises(ValueError, match="nonpaired"):
        operator.execute(**z.arguments)
    assert not z.calls


def test_wrong_cost_missing_or_reordered(tmp_path, monkeypatch):
    z = fakes.setup(tmp_path, monkeypatch)
    plan = worker.load_plan(z.plan, z.ticket["plan"])
    assert len(plan["items"]) == 4
    for indices in ([1, 2, 3], [2, 3, 0, 1], [0, 1, 3], [1, 3]):
        bad = dict(plan, items=[plan["items"][i] for i in indices])
        bad["arms"] = worker.layout(bad["items"])
        z.plan.unlink()
        pin = worker.save(z.plan, bad)
        ticket = dict(z.ticket, plan=pin)
        with pytest.raises(ValueError, match="cost or terminal"):
            operator.execute(**dict(z.arguments, review=fakes.publish(z, ticket)))
    bad = deepcopy(plan)
    bad["items"][0]["step"] += 1
    bad["items"][0]["positions"] += 524288
    z.plan.unlink()
    ticket = dict(z.ticket, plan=worker.save(z.plan, bad))
    with pytest.raises(ValueError, match="order or checkpoint"):
        operator.execute(**dict(z.arguments, review=fakes.publish(z, ticket)))
    assert not z.calls


def test_peer_conflict_and_restarts(tmp_path, monkeypatch):
    z = fakes.setup(tmp_path, monkeypatch)
    op = operator.execute(**z.arguments)["operation"]
    pin = fakes.publish(z, op)
    peer = dict(project_id=ops.PROJECT, name="peer", gpu_count=8, status="job_restarting")
    z.peers = [dict(peer, job_id="a", gpu_count=24), dict(peer, job_id="omitted")]
    with pytest.raises(ValueError, match="commitment limit"):
        operator.execute(**z.arguments, operation=pin, dispatch_job=True)
    z.jobs["omitted"] = z.peers.pop()
    with pytest.raises(ValueError):
        operator.execute(**z.arguments, operation=pin, dispatch_job=True)
    z.jobs["omitted"].update(status="job_succeeded")
    restarted = z.names[0] + "001"
    z.peers.append(dict(peer, job_id=restarted))
    z.jobs[restarted] = z.peers[-1]
    with pytest.raises(ValueError, match="active job conflicts with terminal cache"):
        operator.execute(**z.arguments, operation=pin, dispatch_job=True)
    assert "CreateJob" not in z.calls
    assert not (z.locks / "score-active.json").exists()


def test_reconciliation_keeps_counts_and_loss_separate():
    h, observer = digest("id"), digest("observer")
    raw = fakes.dev.aggregate([fakes.parts("x", i) for i in range(8)])
    fresh = {k: v for k, v in raw.items() if k not in ("rows", "trials", "constructed")}
    old = deepcopy(fresh)
    from evaluation import linked

    old["linked"] = dict(
        oracle=False,
        protocol=linked.VERSION,
        bindings=linked.BINDINGS,
        split="development",
        panel=fresh["panel"],
        tokenizer=fresh["tokenizer"],
        world=8,
        decoder=fresh["decoder"],
        overall=dict(queries=512, tokens=1999, learned=dict(causal_nll=2.0)),
    )
    sample = dict(checkpoint=h, observer=observer, development=fresh)
    args = dict(screen=dict(family=None, decoder="diffusion"), checkpoint=h, observer=observer)
    assert replay.reconcile(old, sample, **args)["consistent"]
    score = fresh["domains"]["english"]
    score.update(exact=score["exact"] + 1, removed=score["removed"] + 1)
    drift = replay.reconcile(old, sample, **args)
    assert not drift["consistent"] and drift["count_delta"]["english"]["net"] == 0
    score.update(exact=score["exact"] - 1, removed=score["removed"] - 1)
    score["short"]["nll"] += 5e-7
    assert replay.reconcile(old, sample, **args)["consistent"]
    score["short"]["nll"] += 1.0e-6
    assert not replay.reconcile(old, sample, **args)["consistent"]
    with pytest.raises(ValueError):
        replay.reconcile(old, dict(sample, observer=digest("other")), **args)


def test_no_dispatch_flag_elsewhere():
    for mode, flag in (
        ("preview", "--dispatch"),
        ("replay", "--dispatch"),
        ("operation", "--disp"),
    ):
        argv = ["--private", "/inert", "--pilot", "/inert", mode, "--review", digest("x")]
        if mode != "preview":
            argv += ["--operation", digest("x")]
        if mode == "replay":
            argv += ["--receipt", digest("y")]
        with pytest.raises(SystemExit) as exc:
            main(argv + [flag])
        assert exc.value.code == 2


def test_roster_requires_explicit_exception_and_unambiguous_coverage(monkeypatch):
    monkeypatch.setattr(contract.bridge, "_lock", lambda *args: None)
    key = digest("authorized")
    ticket = dict(
        version=contract.VERSION,
        id="score-finalists",
        minutes=90,
        approval=key,
        shortlist=key,
        plan=key,
        commit=key,
        release=key,
        terminals={"one": dict(evidence=key, report=key)},
        exceptions={},
    )
    lock = dict(finalists=["one", "two"], screens={"two": dict(checkpoint=key)})
    with pytest.raises(ValueError):
        contract.roster(ticket, lock)
    row = dict(id="two", status="held", from_checkpoint=key, audit=key)
    ticket["exceptions"] = {"two": row}
    assert contract.roster(ticket, lock) == ["one"]
    for patch in [
        dict(status="complete"),
        dict(audit=None),
        dict(from_checkpoint=digest("stranger")),
    ]:
        with pytest.raises(ValueError):
            contract.roster(dict(ticket, exceptions={"two": dict(row, **patch)}), lock)
    for patch in [dict(finalists=["one", "two", "two"]), dict(finalists=["one", "three"])]:
        with pytest.raises(ValueError):
            contract.roster(ticket, dict(lock, **patch))
    with pytest.raises(ValueError):
        contract.roster(
            dict(
                ticket,
                terminals={"one": ticket["terminals"]["one"], "two": ticket["terminals"]["one"]},
                exceptions={},
            ),
            lock,
        )


def test_score_release_matches_reader_and_rejects_hidden_dependency(tmp_path, monkeypatch):
    local = tmp_path / "local"
    root = local / "experiments/icml2027/phase_c_handoff"
    monkeypatch.setattr(contract, "ROOT", root)
    private = tmp_path / "private"
    scored = private / "release" / digest("scored")
    files = {
        "experiments/hl-block200/" + p for p in ("model.py", "evaluate.py", "links.py", "data.py")
    }
    files.update(
        "experiments/icml2027/ops/" + p
        for p in ("__init__.py", "controller.py", "worker.py", "worker.sh")
    )
    files.update(
        "experiments/icml2027/" + p + "/__init__.py"
        for p in (
            "evaluation",
            "training",
            "controls",
            "architecture",
            "finalist_dev",
            "finalist_worker",
        )
    )
    for base in [local, scored]:
        for rel in files:
            path = base / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# inert\n")

    def manifest():
        path = scored / "files.sha256"
        path.write_text("".join(f"{ops.digest(scored/rel)}  {rel}\n" for rel in sorted(files)))
        return dict(commit=scored.name, release=ops.digest(path))

    assert contract.score_release(private, manifest()) == scored
    extra = "experiments/icml2027/training/stale.py"
    files.add(extra)
    (scored / extra).write_text("# also inert")
    with pytest.raises(ValueError, match="inventory"):
        contract.score_release(private, manifest())
    files.remove(extra)
    (scored / extra).unlink()
    (scored / "experiments/icml2027/finalist_worker/__init__.py").write_text("# drift")
    with pytest.raises(ValueError, match="implementation"):
        contract.score_release(private, manifest())


def test_retention_includes_publications_outside_the_selected_pair(tmp_path, monkeypatch):
    z = fakes.setup(tmp_path, monkeypatch)
    name = z.names[0]
    fixed = deepcopy(z.terminal[name])
    original = contract.intake.build
    key = next(
        k
        for k in fixed["retained"]
        if k not in {"512", "2048", str(fixed["match"]["published"]["step"])}
    )
    fixed["retained"][key] = digest("unrelated sidecar")
    pin = digest(fixed)

    def replacement(*args, **kw):
        if args[-1] == name and kw.get("terminal"):
            return dict(dispatched=False, evidence=fixed, evidence_sha256=pin)
        return original(*args, **kw)

    monkeypatch.setattr(contract.intake, "build", replacement)
    ticket = deepcopy(z.ticket)
    ticket["terminals"][name]["evidence"] = pin
    with pytest.raises(ValueError, match="terminal retention"):
        operator.execute(**dict(z.arguments, review=fakes.publish(z, ticket)))
    assert not z.calls


def test_changed_allocation_rejects_the_previous_review(tmp_path, monkeypatch):
    z = fakes.setup(tmp_path, monkeypatch)
    args = launch(z)
    receipt = fakes.measure(z)
    first = operator.execute(**args, receipt=receipt)
    status = z.private / "ledger" / z.id / "001" / "closed.json"
    old = ops.read(status)
    fakes.source.save(status, dict(old, running_time_ms=int(old["running_time_ms"]) + 1000))
    changed = operator.execute(**args, receipt=receipt)
    assert first["bridge_sha256"] == changed["bridge_sha256"]
    assert first["evidence_sha256"] != changed["evidence_sha256"]
    for pin in [first["evidence_sha256"], first["bridge_sha256"]]:
        with pytest.raises(ValueError, match="different reviewed evidence"):
            operator.execute(**args, receipt=receipt, evidence=pin)
    assert not z.calls


def test_getjob_after_creation_must_return_the_same_identity(tmp_path, monkeypatch):
    z = fakes.setup(tmp_path, monkeypatch)
    base = ops.q

    def wrong(method, params):
        got = base(method, params)
        if method == "GetJob" and "CreateJob" in z.calls:
            return dict(got, job_id="another-id")
        return got

    monkeypatch.setattr(ops, "q", wrong)
    with pytest.raises(ValueError, match="changed job identity"):
        launch(z)
    assert z.calls.count("CreateJob") == 1
    assert (z.private / "ledger" / z.id / "001" / "receipt.json").exists()
    with pytest.raises(ValueError):
        operator.execute(**z.arguments)
    assert z.calls.count("CreateJob") == 1


@pytest.mark.parametrize("arm", ["held", "done"])
@pytest.mark.parametrize("status", ["job_restarting", "job_running", "job_queuing", "unknown"])
def test_new_attempt_invalidates_score_readiness(arm, status):
    op = dict(terminals={"done": {}}, exceptions={"held": {}})
    snapshot = dict(
        states={
            "unrelated/001": dict(status="job_running"),
            arm + "/001": dict(status="job_succeeded"),
            arm + "/002": dict(status=status),
        }
    )
    with pytest.raises(ValueError, match="still active"):
        operator.settled_cohort(snapshot, op)
    snapshot["states"][arm + "/002"]["status"] = "job_succeeded"
    operator.settled_cohort(snapshot, op)


def test_handoff_keeps_peer_from_first_inventory(tmp_path, monkeypatch):
    from phase_c_intake.tests.test_reservation import omitted_then_replaced

    z = fakes.setup(tmp_path, monkeypatch)
    op = operator.execute(**z.arguments)["operation"]
    pin = fakes.publish(z, op)
    query, pages = omitted_then_replaced(z)
    monkeypatch.setattr(ops, "q", query)
    with pytest.raises(ValueError, match="commitment limit"):
        operator.execute(**z.arguments, operation=pin, dispatch_job=True)
    assert not pages
    assert "CreateJob" not in z.calls
    assert not (z.locks / "score-active.json").exists()

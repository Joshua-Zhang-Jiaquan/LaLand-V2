"""Invented approvals and clocks. No model, corpus, case panel or scheduler."""

from types import SimpleNamespace

import pytest

from paired_closure import export as e, history

h = e.c.digest


def scenario(monkeypatch, tmp_path):
    roles = e.contract.ROLES
    runs, approvals, crossing, points = {}, {}, {}, {}
    models = {
        r: dict(
            source=h(r),
            decoder="ar",
            region_metric="coarse_top4",
            parameters=200_000_000,
            rounds=2 - i,
        )
        for i, r in enumerate(roles)
    }
    lock_pin, release = h("approved"), h("release")
    for seed in e.SEEDS:
        key = str(seed)
        pair = runs[key] = dict(order=h(seed))
        arms = {}
        crossing[key] = dict(lock=lock_pin, seed=seed, arms=arms)
        for role in roles:
            name = pair[role] = f"{role}-{seed}"
            approvals[name] = dict(permit=h(["permit", name]), boundary=h(["boundary", name]))
            step = {42: 9600, 43: 11700, 44: e.END}[seed]
            arms[role] = dict(
                step=e.END,
                sha256=h([name, e.END]),
                crossing_sha256=h([name, step]),
                release=dict.fromkeys(("parent16", "parent65", "staged"), release),
            )
            exposure = e.decision.exposure(step)
            points[name] = dict(
                id=name,
                step=step,
                sha256=arms[role]["crossing_sha256"],
                stage=exposure["stage"],
                positions=exposure["positions"],
                hours=100.0,
            )
    intent = dict(
        runs=runs,
        models=models,
        stage="confirmation",
        trainer_hours=100.0,
        hour_tolerance=0.02,
        inventory=h("inputs"),
        bands=[0, 0.5, 1],
        candidate=h("loop"),
        control=h("single"),
    )
    review = dict(
        version=e.VERSION,
        runs=approvals,
        crossings=crossing,
        registered=h(intent),
        registration=h("registration"),
        approved=lock_pin,
    )
    fake = SimpleNamespace(
        approved=lock_pin,
        registered=h(intent),
        packet=dict(intent=intent),
        lock=dict(owners=approvals, release_sha256=release),
        run=lambda name: name,
    )
    fake.verify = lambda: fake
    monkeypatch.setattr(e.registration, "Registration", lambda *args: fake)
    monkeypatch.setattr(e, "_artifact", lambda vault, pin: pin)
    monkeypatch.setattr(e.gates, "layout", lambda root, run: root)

    def receipt(reg, root, witness, pin):
        assert h(witness) == pin
        rows = [points[runs[str(witness["seed"])][r]] for r in roles]
        drift = max(r["hours"] for r in rows) / 100 - 1
        return dict(
            checkpoints=rows,
            requested_trainer_hours=100,
            tolerance=0.02,
            max_relative_overshoot=drift,
            within_tolerance=drift <= 0.02,
        )

    def terminal(paths, name, permit, pins, checkpoint):
        role, key = name.split("-")
        packet = dict(
            run_id=name,
            seed=int(key),
            order=runs[key]["order"],
            source=h(role),
            inventory=intent["inventory"],
            variant=intent[role],
            step128=dict(decoder="ar", region_metric="coarse_top4", rows=["private sentinel"]),
            stages=[dict(checkpoint=checkpoint, step=e.END)],
        )
        return packet, 100.0 if points[name]["step"] == e.END else 120.0, 121.0

    monkeypatch.setattr(e.receipts, "crossing", receipt)
    monkeypatch.setattr(e, "terminal", terminal)
    monkeypatch.setattr(e.stages, "review", lambda p, **kw: dict(complete=True, passed=True))
    monkeypatch.setattr(
        e,
        "_work",
        lambda paths, run, step: dict(
            cost_trace=h(["trace", run]),
            crossing=step * 80,
            final=e.END * 80,
            proof=dict(detail="private sentinel"),
        ),
    )
    return review, points, lambda: e.replay(tmp_path, tmp_path, review, expected=h(review))


def test_pair_reconstruction_and_redaction(monkeypatch, tmp_path):
    review, points, run = scenario(monkeypatch, tmp_path)
    result = run()
    report = result.report
    assert b"private sentinel" not in e.c.canonical(report)
    assert report["histories_sha256"] == h(result.histories)
    assert report["all_matched"] == {"positions": True, "gpu_hours": True}
    assert report["within_cost_target"] and not report["matched_524k_exposure"]
    assert report["target_by_seed"]["44"]["both_exposed_524k"]
    assert report["comparisons"]["positions"][-1] == report["comparisons"]["gpu_hours"][-1]
    assert all(
        p["candidate"]["training"]["positions"] == 10**10
        for p in report["comparisons"]["positions"]
    )
    points["candidate-42"]["hours"] = 104
    bad = run().report
    assert bad["all_matched"] == {"positions": True, "gpu_hours": False}
    assert not bad["within_cost_target"]
    review["crossings"]["43"]["seed"] = 42
    with pytest.raises(ValueError, match="pair witness"):
        run()


def test_changed_cost_and_work(monkeypatch, tmp_path):
    review, points, run = scenario(monkeypatch, tmp_path)
    points["candidate-44"]["hours"] = 102
    with pytest.raises(ValueError, match="cumulative"):
        run()
    points["candidate-44"]["hours"] = 100
    monkeypatch.setattr(
        e, "_work", lambda *a: dict(cost_trace=h("trace"), crossing=True, final=1, proof={})
    )
    with pytest.raises(ValueError, match="matrix work"):
        run()
    review["runs"]["candidate-42"]["boundary"] = "unapproved"
    with pytest.raises(ValueError, match="terminal approvals"):
        run()


def test_every_approved_segment_including_pause(monkeypatch, tmp_path):
    """Verify approvals on old permits even when a later permit exists."""
    paths = SimpleNamespace(parent65=tmp_path, out=tmp_path, home=lambda i: tmp_path)
    run = SimpleNamespace(release=h("release"))
    pin = lambda w: h(f"boundary-{w}.json")
    parent = dict(
        paired=dict(boundaries={"16384": pin(16384), "65536": pin(65536)}),
        origin=dict(preflight_sha256=h("preflight")),
    )
    plans = {w: dict(width=w, policy={}) for w in e.stages.CAPS}
    monkeypatch.setattr(history.gates, "parent_plan", lambda r: plans[16384])
    monkeypatch.setattr(history.gates, "prior_boundary", lambda *a: None)
    monkeypatch.setattr(history.admission, "stage_plan", lambda *a: (plans[65536], None))
    monkeypatch.setattr(
        history.proof,
        "operator_plan",
        lambda p: plans[65536 if p.name == "continuation.json" else int(p.stem.split("-")[1])],
    )
    monkeypatch.setattr(history, "sha", lambda p: h(p.name))
    saved = {}
    monkeypatch.setattr(history.c, "checked_plan", lambda path, pin: saved[pin])
    clearance = [None, pin(16384), h("preflight"), pin(131072), pin(262144)]
    for i, w in enumerate(e.stages.CAPS):
        s = history.gates.Stage(w)
        for step in (s.first, s.profile + 1, s.profile + 2):
            saved[str(step)] = dict(
                release_sha256=run.release,
                clearance_sha256=clearance[i],
                plan=plans[w],
                until=s.profile if step == s.first else s.last,
                qualification_sha256=None if step == s.first else h(f"qualification-{w}.json"),
            )

    def verify():
        history._approvals(paths, run, dict(grants={k: k for k in saved}), parent)

    verify()
    saved["11004"]["clearance_sha256"] = pin(65536)
    with pytest.raises(ValueError, match="approval"):
        verify()
    del saved["11004"]
    del saved["11003"]
    with pytest.raises(ValueError, match="missing profile"):
        verify()

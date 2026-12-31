"""Synthetic review and resume chains with sealed cases, scheduler and GPUs absent."""

from dataclasses import asdict
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from state_loop import recipe
import state_review as r


def hashed(s):
    return hashlib.sha256(s.encode()).hexdigest()


def store(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, sort_keys=True))
    return p


@pytest.fixture
def context(monkeypatch):
    monkeypatch.setattr(r.ledger, "PROJECT", hashed("generated"))
    return dict(
        commit=hashed("commit"),
        source=recipe.identity("research"),
        release=hashed("release"),
        prior=hashed("study"),
        billing=r.ledger.PROJECT,
        teacher=r.TEACHER_DIGEST,
        teacher_sidecar=r.mount.SIDECAR,
    )


def completed(context, arm, step, history, count=1):
    rid = recipe.design(arm)["id"]
    cursor = dict(step=step, file=f"step-{step:06d}.pt", sha256=hashed(str(step)))
    gate_steps = [k for k in r.gates.STOPS if k <= step]
    done = step in r.STOPS
    return dict(
        arm=arm,
        id=rid,
        step=step,
        context=r.digest(context),
        status="complete" if done else "paused at checkpoint",
        positions=r.replay.TOKENS[step],
        update_hours=count / 2,
        scheduler_hours=float(count),
        passed=done,
        attempts=count,
        archive=history,
        evidence=hashed("audit"),
        cursor=r.digest(cursor),
        score=r.digest({"promotion": True}),
        profile=r.digest({"generated": True}),
        canonical=r.digest({"canonical": True}) if step >= 8834 else None,
        gates=dict(steps=gate_steps, chain=hashed("gate") if gate_steps else None),
    )


@pytest.mark.parametrize("arm", recipe.ROSTER)
def test_review_and_worker_registration(tmp_path, monkeypatch, context, arm):
    # Substitute generated measurements only. Keep the real stop and restore paths.
    overrides = r.train._preflight.__globals__
    monkeypatch.setitem(overrides, "profile", lambda out: {"generated": True})
    monkeypatch.setitem(
        overrides,
        "long_eval",
        SimpleNamespace(
            _checked=lambda *a: True, references=lambda *a: [{"canonical": True}]
        ),
    )
    monkeypatch.setattr(r.layout, "cases", lambda *a: r.layout.CASES)
    monkeypatch.setattr(r.layout, "summary", lambda *a: {})
    previous = None
    phases = []
    for count, stop in enumerate(r.STOPS, 1):
        result = r.plan(arm, stop, 90, context, previous)
        ticket = result["ticket"]
        rid = recipe.design(arm)["id"]
        cfg = recipe.Recipe(**result["configs"][rid])
        phases.append(recipe.spec_for(result["configs"][rid], 90)["phase"])
        assert ticket["attempts"][rid] == f"{count:03d}"
        assert r.digest(ticket) == result["review"]
        assert ticket["teacher"] == cfg.teacher_sha256
        r.train.preflight(cfg, tmp_path, ticket)
        out = tmp_path / rid
        rec = dict(
            recipe=cfg.fixed(),
            source=ticket["source"],
            seed=42,
            world=8,
            release_sha256=ticket["release"],
        )
        cursor = dict(step=stop, file=f"step-{stop:06d}.pt", sha256=hashed(str(stop)))
        store(out / "latest.json", cursor)
        store(out / "run.json", rec)
        store(
            out / f"step-{stop:06d}.json",
            dict(**cursor, **rec, tokens=r.replay.TOKENS[stop]),
        )
        store(out / f"dev-{stop}.json", dict(promotion=True))
        previous = completed(context, arm, stop, hashed("record"), count)
    assert phases == ["screen"] * 4 + ["finalist"] * 4 + ["reserve"] * 2
    with pytest.raises(ValueError):
        r.plan(arm, r.STOPS[-1], 90, context, previous)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("teacher", "1" * 64),
        ("billing", "2" * 64),
        ("source", "x"),
        ("teacher_sidecar", "3" * 64),
    ],
)
def test_changed_context(context, field, bad):
    with pytest.raises(ValueError):
        r.plan("P1", 120, 90, {**context, field: bad})


def test_no_skip_and_no_held(context):
    with pytest.raises(ValueError):
        r.plan("P1", 8834, 90, context)
    prev = completed(context, "P1", 4096, hashed("history"))
    proposal = r.plan("P1", 8834, 90, context, prev)
    prev["gates"]["steps"].append(8834)
    assert r.digest(proposal["ticket"]) == proposal["review"]
    with pytest.raises(ValueError):
        r.plan("P1", 8834, 90, context, prev)
    for invalid in (1, 2, 119, 11778, True, 120.0):
        with pytest.raises(ValueError):
            r.target(invalid)
    prev = completed(context, "P1", 8834, hashed("history"))
    for bad in [
        dict(arm="D2"),
        dict(score=None),
        dict(profile=None),
        dict(context=hashed("other")),
        dict(status="held at development gate"),
        dict(passed=False),
        dict(update_hours=2),
        dict(positions=0),
        dict(attempts=False),
        dict(gates=dict(steps=[128], chain=hashed("x"))),
    ]:
        with pytest.raises(ValueError):
            r.plan("P1", 8954, 90, context, dict(prev, **bad))


def write_job(private, root, context, step, num, previous):
    p = r.plan("P2", step, 60, context, previous)
    rid = recipe.design("P2")["id"]
    spec = recipe.spec_for(p["configs"][rid], 60)
    paths = []
    for directory in (private, root):
        attempt = f"{num:03d}"
        where = directory / "ledger" / rid / attempt
        store(
            directory / "locks" / recipe.VERSION / (p["review"] + ".json"), p["ticket"]
        )
        spec_hash = r.sha(store(where / "spec.json", spec))
        store(where / "config.json", spec["config"])
        store(
            where / "manifest.json",
            dict(
                name=rid + "/" + attempt,
                spec=spec_hash,
                commit=context["commit"],
                release=context["release"],
                iterative_review=p["review"],
                inputs={r.TEACHER: r.TEACHER_DIGEST},
                phase=spec["phase"],
            ),
        )
        paths.append(where)
    host, worker = paths
    (worker / "exit").write_text("0 100")
    store(
        host / "request.json",
        dict(
            name=f"laland-v2-ic27-{rid}-{num:03d}",
            max_running_time_ms=3600000,
            project_id="generated",
            workspace_id="w",
            logic_compute_group_id="g",
            command=r.reviewed_command(
                root,
                worker,
                root.parent.parent / "pilot",
                context["commit"],
                r.sha(host / "manifest.json"),
            ),
            task_priority=4,
            framework_config=[dict(instance_count=1)],
        ),
    )
    jid = f"fixture-{num}"
    store(
        host / "receipt.json", dict(job_id=jid, **r.mount.read(host / "request.json"))
    )
    store(
        host / "closed.json",
        dict(job_id=jid, status="job_succeeded", running_time_ms=450000),
    )
    return paths


def test_replay_history_including_pause(context, tmp_path):
    pilot = tmp_path / "pilot"
    a, b = tmp_path / "a", r.mount.shared(pilot)
    rid = recipe.design("P2")["id"]
    assert r.history(a, b, rid, context, pilot=pilot) is None
    previous = None
    # Simulate an in-stage clean pause at step 4096 and a reviewed continuation.
    for i, requested in enumerate([120, 8834, *r.STOPS[1:]], 1):
        host, worker = write_job(a, b, context, requested, i, previous)
        actual = r.history(a, b, rid, context, pilot=pilot)
        assert actual["attempts"] == i and actual["paid"] == i
        step = 4096 if i == 2 else requested
        previous = completed(context, "P2", step, actual["archive"], i)
    changed = r.mount.read(host / "request.json")
    altered = dict(changed, command="bash unexpected.sh")
    store(host / "request.json", altered)
    receipt = r.mount.read(host / "receipt.json")
    store(host / "receipt.json", dict(receipt, command=altered["command"]))
    with pytest.raises(ValueError):
        r.history(a, b, rid, context, pilot=pilot)
    store(host / "receipt.json", receipt)
    store(host / "request.json", dict(changed, task_priority=3))
    with pytest.raises(ValueError):
        r.history(a, b, rid, context, pilot=pilot)
    store(host / "request.json", changed)
    (worker / "config.json").write_text("{}")
    with pytest.raises(ValueError):
        r.history(a, b, rid, context, pilot=pilot)


def test_reject_stale_gate_chain(tmp_path, monkeypatch):
    calls = []

    def vote(out, step, *, ticket, expected, parent):
        assert parent == (hashed(str(calls[-1])) if calls else None)
        calls.append(step)
        return dict(
            through=step,
            chain=hashed(str(step)),
            passed=None if step == 128 else step != 11650,
        )

    monkeypatch.setattr(r, "inspect_gate", vote)
    with pytest.raises(ValueError):
        r.gate_chain(tmp_path, 11778, {}, hashed("t"))
    assert calls == [128, 8834, 10882, 11394, 11650]


def test_parent_cost_reconciled(tmp_path, monkeypatch):
    arms = r.ledger.ARMS
    snapshot = {k: dict(stop=11778, checkpoint=hashed(k), eligible=125.0) for k in arms}
    monkeypatch.setattr(r.ledger, "collect", lambda p, marks: {"generated": marks})
    monkeypatch.setattr(
        r.ledger, "calculate", lambda data: (snapshot, {}, {"screen": 0.0})
    )
    monkeypatch.setattr(
        r.ledger,
        "meta",
        lambda k, n: dict(positions=10**10, reported_gate=True, checkpoint=hashed(k)),
    )
    assert r.cost_context(tmp_path)["credited"] == 500
    snapshot["H2"]["eligible"] = 124.0
    with pytest.raises(ValueError):
        r.cost_context(tmp_path)


def test_registered_parameters(context):
    for arm in recipe.ROSTER:
        with torch.device("meta"):
            cfg = recipe.Recipe(**recipe.design(arm, 120))
            model = cfg.build()
        params = list(model.parameters())
        run = dict(
            params=sum(p.numel() for p in params),
            trainable=sum(p.numel() for p in params if p.requires_grad),
            config=asdict(model.cfg),
            recipe=cfg.fixed(),
            seed=42,
            world=8,
            teacher_params=100,
            source=context["source"],
            release_sha256=context["release"],
            inventory="",
            long_dev="",
            screen="",
            annotations=None,
        )
        r._check_model(run, cfg, run, context)
        for bad in (dict(trainable=200526883), dict(teacher_params=0)):
            with pytest.raises(ValueError):
                r._check_model(dict(run, **bad), cfg, run, context)

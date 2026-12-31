"""Link the real proposal builder to the synthetic storage and worker fixture."""

from dataclasses import asdict
import json
import shlex

import pytest

import state_review as r
from state_mount import command
from state_mount.tests.test_mount import example
from state_loop import recipe, worker


def test_generated_ticket_stages_and_resumes(example, monkeypatch):
    x = example
    monkeypatch.setattr(r, "TEACHER_DIGEST", x.review["teacher"])
    monkeypatch.setattr(r.ledger, "PROJECT", r.digest("synthetic"))
    monkeypatch.setattr(r.ops, "git", lambda *args: x.review["commit"])
    monkeypatch.setattr(recipe.schedule, "check_calendar", lambda t: None)
    monkeypatch.setattr(r.ops, "q", lambda *a: pytest.fail("scheduler query"))
    monkeypatch.setattr(r, "cost_context", lambda p: dict(previous="complete"))
    monkeypatch.setattr(
        r.layout,
        "commitment",
        lambda p, full=True: r.layout.CASES if full else r.layout.SUFFIXES,
    )
    monkeypatch.setitem(worker.launch.__globals__, "REPO", x.code)
    arm = "P2"
    request = (x.private, x.pilot, x.review["commit"], arm)
    proof = r.prepare(*request, 120, 90)
    assert not (x.private / "ledger" / recipe.design(arm)["id"]).exists()
    assert not x.root.exists()
    batch = x.prepare(arm, review_update=proof["ticket"])
    text = command(batch.args)
    cli = shlex.split(text)
    assert cli[-4:] == [str(batch.remote), str(x.root), str(x.pilot), batch.args[-1]]
    assert batch.ticket.stem == proof["review"]
    args, minutes = worker.launch(batch.remote, x.root, x.pilot, batch.args[-1])
    assert "state_loop.train" in args and minutes == 90
    # Synthesize a completed qualification with the actual recipe metadata.
    path = batch.work
    rid = batch.rid
    token = "synthetic project"
    monkeypatch.setattr(
        r.ledger, "PROJECT", r.hashlib.sha256(token.encode()).hexdigest()
    )
    # Any changed accounting identity must be rejected before the checkpoint.
    r.ops.save(
        path / "request.json",
        dict(
            name=f"laland-v2-ic27-{rid}-001",
            max_running_time_ms=5400000,
            project_id=token,
            workspace_id="w",
            logic_compute_group_id="g",
            command=text,
            task_priority=4,
            framework_config=[dict(instance_count=1)],
        ),
    )
    r.ops.save(
        path / "receipt.json",
        dict(job_id="generated", **r.mount.read(path / "request.json")),
    )
    r.ops.save(
        path / "closed.json",
        {"job_id": "generated", "status": "job_succeeded", "running_time_ms": 450000},
    )
    (batch.remote / "exit").write_text("0 100")
    with pytest.raises(ValueError):
        r.prepare(*request, 8834, 90)
    monkeypatch.setattr(r.ledger, "PROJECT", proof["ticket"]["billing"])
    ticket = r.mount.read(path / "request.json")
    # Restore the same genuinely hashed project used in the original proposal.
    ticket["project_id"] = json.dumps("synthetic")
    r.ops.save(path / "request.json", ticket)
    r.ops.save(path / "receipt.json", dict(job_id="generated", **ticket))
    assert (
        r.hashlib.sha256(ticket["project_id"].encode()).hexdigest()
        == proof["ticket"]["billing"]
    )
    out = x.root / "results" / rid
    out.mkdir(mode=0o700)
    cfg = recipe.Recipe(**recipe.design(arm, 120))
    record = dict(
        recipe=cfg.fixed(),
        source=proof["ticket"]["source"],
        seed=42,
        world=8,
        inventory=r.config.INVENTORY,
        long_dev=r.config.LONG_DEV,
        screen="a" * 64,
        annotations=None,
        config=asdict(recipe.preset(arm)),
        release_sha256=x.review["release"],
    )
    r.ops.save(
        out / "run.json",
        dict(
            **record,
            requested=120,
            params=r.PARAMETERS[0],
            trainable=r.PARAMETERS[1],
            teacher_params=99,
        ),
    )
    (out / "status").write_text("complete")
    payload = out / "step-000120.pt"
    payload.write_bytes(b"mock")
    payload.chmod(0o600)
    cursor = dict(step=120, file=payload.name, sha256=r.sha(payload))
    r.ops.save(out / "latest.json", cursor)
    r.ops.save(
        payload.with_suffix(".json"),
        dict(**record, **cursor, replays={}, hours=0.5, tokens=r.replay.TOKENS[120]),
    )
    dev = dict(causal=3.0, hours=0.5)
    r.ops.save(out / "dev-120.json", dev)
    with (out / "training.jsonl").open("w") as f:
        for i in range(1, 121):
            row = dict(
                step=i,
                tokens=r.replay.TOKENS[i],
                hours=i / 240,
                width=16384,
                batch=32,
                stage=0,
                seconds=1.0,
                throughput=524288,
                objective=3.0,
                grad=1.0,
                dev=3.0,
                peak_board_fraction=0.5,
            )
            print(json.dumps(row), file=f)
    # Stub only expensive numerical evidence and payload checks, covered elsewhere.
    import state_profiles

    monkeypatch.setattr(
        state_profiles, "verify", lambda *a, **kw: {"16384": r.digest({"width": 16384})}
    )
    fields = r.mount.read(payload.with_suffix(".json"))
    fields.pop("sha256")
    monkeypatch.setattr(
        r.checkpoint,
        "load",
        lambda *a, **k: (
            None,
            dict(positions=r.replay.TOKENS[120], metadata=r.digest(fields)),
        ),
    )
    monkeypatch.setattr(r.layout, "cases", lambda d: r.layout.CASES)
    monkeypatch.setattr(r.layout, "summary", lambda d: {})
    monkeypatch.setattr(r.common, "profile", lambda p: {"width": 16384})
    monkeypatch.setitem(r.train._preflight.__globals__, "profile", r.common.profile)
    result = r.prepare(*request, 8834, 90)
    assert result["ticket"]["attempts"][rid] == "002"
    assert result["ticket"]["scores"][rid] == r.digest(dev)
    assert result["ticket"]["cursors"][rid] == r.digest(cursor)
    assert result["ticket"]["history"][rid]["update_hours"] == pytest.approx(120 / 450)
    assert result["ticket"]["history"][rid]["scheduler_hours"] == 1.0
    with pytest.raises(ValueError):
        r.prepare(*request, 8954, 90)
    (out / "status").write_text("held at development gate")
    with pytest.raises(ValueError):
        r.prepare(*request, 8834, 90)

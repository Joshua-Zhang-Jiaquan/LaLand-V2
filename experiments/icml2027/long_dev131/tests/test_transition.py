"""Private readback, fail-closed admission and stage projection on generated fixtures."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from confirmation import stages
from data import read, sha, save
from long_training import contract as c

from .synthetic import make, development, measurement
from .. import contract as t, verify, worker


@pytest.fixture(scope="module")
def z(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        yield make(tmp_path_factory.mktemp("invented"), patch)


def replay(z):
    return verify.replay(
        z.parent, z.child, z.out, expected_sha256=z.stamp, checkpoint_sha256=z.checkpoint
    )


def stage_chain(result):
    # These identifiers are deliberately synthetic. The observer never supplies
    # them to actual confirmation or generates a confirmation lock.
    packet = dict(
        **result["stage_prefix"],
        protocol=stages.PROTOCOL,
        schedule=stages.schedule_id(),
        tokenizer=stages.TOKENIZER,
        inventory=stages.INVENTORY,
        seed=42,
        source=c.digest("observer"),
        order=c.digest("synthetic-order"),
        variant=c.digest("synthetic-variant"),
    )
    return stages.review(packet, expected_sha256=c.digest(packet))


def test_match_and_keep_historical_outputs_immutable(z):
    def fingerprint():
        return {
            (folder.name, p.name): sha(p)
            for folder in (z.parent, z.child, z.out)
            for p in folder.iterdir()
            if p.is_file()
        }

    before = fingerprint()
    q = replay(z)
    assert q["passed"] and q["report"] == z.report
    assert q["plan_sha256"] == c.digest(z.plan)
    assert q["previous_hours"] == z.plan["previous_hours"]
    assert q["evaluation_gpu_hours"] == pytest.approx(8 * 90 / 3600)
    assert q["continuation_sha256"] == z.pins["continuation_sha256"]
    assert q["qualification_sha256"] == z.pins["qualification_sha256"]
    assert not q["summary"]["promotion"] and q["summary"]["review_required"]
    assert q["summary"]["references"] == [128, 8834]
    assert q["summary"]["natural_documents"] == 256 and q["summary"]["constructed_streams"] == 40
    assert q["summary"]["trials"] == 40 and q["summary"]["linked"]["queries"] == 512
    assert read(z.child / t.BOUNDARY)["promotion"] is False
    assert read(z.child / t.BOUNDARY)["requires_131072"] is True
    projection = stage_chain(q)
    assert not projection["complete"] and not projection["stopped"]
    assert projection["checked"][-1]["check_131072"]["passed"]
    assert fingerprint() == before
    assert not list(z.child.glob("*131072*"))
    public = (z.out / "aggregate.json").read_text()
    for field in (
        "fingerprint",
        "records",
        "source",
        "suffix",
        "checkpoint",
        "rows",
        "docs",
        "order",
    ):
        assert f'"{field}"' not in public


@pytest.mark.parametrize("metric", ["english", "chinese", "math", "qa", "net", "region"])
def test_native_negative_result_is_retained_not_promoted(z, metric):
    raw = development(t.WIDTH, metric)
    result = verify.assess(z.ctx, raw, measurement(z.ctx))
    assert result["passed"] is False and result["summary"]["promotion"] is False
    assert stage_chain(result)["stopped"] is True


def test_replay_negative_without_overwriting_prior(z, tmp_path):
    out = tmp_path / "negative"
    out.mkdir()
    raw = development(t.WIDTH, "qa")
    stamp = verify.publish(out, z.ctx, raw, measurement(z.ctx))
    result = verify.replay(
        z.parent, z.child, out, expected_sha256=stamp, checkpoint_sha256=z.checkpoint
    )
    assert not result["passed"]
    with pytest.raises(FileExistsError):
        verify.publish(out, z.ctx, z.report, measurement(z.ctx))


def test_control_routing_is_unavailable_not_success(z):
    ctx = deepcopy(z.ctx)
    ctx.recipe = SimpleNamespace(model="controls", architecture={"family": "linear"})
    ctx.refs = tuple(development(16384, unrouted=True) for _ in range(2))
    ctx.boundary["development"] = development(65536, unrouted=True)
    good = verify.assess(ctx, development(t.WIDTH, unrouted=True), measurement(ctx))
    assert good["passed"] and good["summary"]["region_metric"] == "unavailable"
    assert good["summary"]["gate"]["domains"]["english"]["region_count"] is None
    bad = verify.assess(ctx, development(t.WIDTH, "net", unrouted=True), measurement(ctx))
    assert not bad["passed"]


def test_only_terminal_student_one_fixed_forward(z, monkeypatch):
    model, recipe = worker.model_for_measurement(z.parent, z.child, z.plan, torch.device("cpu"))
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    events = []

    def score(m, root, settings, n, retrieve):
        assert torch.is_inference_mode_enabled() and not m.training
        events.append((n, retrieve))
        m.train()
        return z.report

    monkeypatch.setattr(worker.train, "evaluate_dev", score)
    assert worker.evaluate(model, recipe, z.data) == z.report
    assert events == [(131072, True)] and not model.training
    with pytest.raises(ValueError):
        worker.model_for_measurement(
            z.parent, z.child, dict(z.plan, checkpoint_sha256="a" * 64), torch.device("cpu")
        )
    with pytest.raises(ValueError):
        worker.separate(z.child / "copy", z.parent, z.child, z.data)


def test_independent_receipts_and_prior_gate(z, tmp_path):
    for key in t.PINS:
        with pytest.raises(ValueError):
            t.inspect(z.parent, z.child, **dict(z.pins, **{key: "f" * 64}))
    with pytest.raises(ValueError):
        verify.replay(
            z.parent, z.child, z.out, expected_sha256="a" * 64, checkpoint_sha256=z.checkpoint
        )
    with pytest.raises(ValueError):
        verify.replay(z.parent, z.child, z.out, expected_sha256=z.stamp, checkpoint_sha256="a" * 64)
    # Only copy the metadata touched before admission. A failed flag must stop
    # the reader before the optimizer checkpoint is opened.
    truncated = tmp_path / "truncated"
    truncated.mkdir()
    for name in (*t.CHILD_FILES, t.CHECKPOINT):
        (truncated / name).write_bytes((z.child / name).read_bytes())
    raw = read(truncated / t.BOUNDARY)
    save(truncated / t.BOUNDARY, dict(raw, gate_65536=False))
    pins = dict(z.pins, dev_sha256=sha(truncated / t.BOUNDARY))
    with pytest.raises(ValueError, match="boundary"):
        t.inspect(z.parent, truncated, **pins)
    save(truncated / t.BOUNDARY, raw)
    (truncated / "status").write_text("running")
    with pytest.raises(ValueError, match="qualification"):
        t.inspect(z.parent, truncated, **z.pins)


def test_locked_measurement_rejects_every_unpaired_edit(z):
    for mutate in (
        lambda r: r.update(span=65536),
        lambda r: r.update(split="confirmation"),
        lambda r: r.update(retrieve=False),
        lambda r: r["trials"].pop(),
        lambda r: r["trials"][1].update(gap=201),
        lambda r: r["constructed"][1].update(suffix="a" * 64),
        lambda r: r["rows"][0].update(source="e" * 64),
        lambda r: r["linked"]["records"][0]["answers"][0]["learned"].update(exact=1),
        lambda r: r["linked"].update(oracle=True),
        lambda r: r["domains"]["english"].update(net=20),
    ):
        bad = deepcopy(z.report)
        mutate(bad)
        with pytest.raises(ValueError):
            verify.assess(z.ctx, bad, measurement(z.ctx))
    for update in (
        dict(seconds=0),
        dict(seconds=float("inf")),
        dict(precision="fp8"),
        dict(world=4),
        dict(plan_sha256="a" * 64),
    ):
        with pytest.raises(ValueError):
            verify.assess(z.ctx, z.report, dict(measurement(z.ctx), **update))
    bad = measurement(z.ctx)
    bad["memory"]["peak_board_fraction"] = 0.968
    with pytest.raises(ValueError):
        verify.assess(z.ctx, z.report, bad)


def test_forged_packet_cannot_substitute_summary(z, tmp_path):
    other = tmp_path / "out"
    other.mkdir()
    marker = read(z.out / "complete.json")
    for name in verify.FILES:
        (other / name).write_bytes((z.out / name).read_bytes())
    (other / "complete.json").write_bytes((z.out / "complete.json").read_bytes())
    target = other / "aggregate.json"
    summary = read(target)
    target.write_bytes(c.canonical(dict(summary, passed=False)))
    with pytest.raises(ValueError, match="digest"):
        verify.replay(
            z.parent, z.child, other, expected_sha256=z.stamp, checkpoint_sha256=z.checkpoint
        )
    # Even with a new outer commitment the numeric reconstruction must agree.
    marker["files"]["aggregate.json"] = sha(target)
    (other / "complete.json").write_bytes(c.canonical(marker))
    with pytest.raises(ValueError, match="aggregate"):
        verify.replay(
            z.parent,
            z.child,
            other,
            expected_sha256=c.digest(marker),
            checkpoint_sha256=z.checkpoint,
        )


def test_changed_boundary_cannot_be_rescued_by_status_or_flag(z, tmp_path):
    import shutil

    child = tmp_path / "copy"
    shutil.copytree(z.child, child)
    originals = {key: (child / key).read_bytes() for key in (t.BOUNDARY, "cost.jsonl")}
    raw = read(child / t.BOUNDARY)
    fake = development(65536, fail="net")
    fake.update(gate_65536=True, requires_131072=True, promotion=False, hours=raw["hours"])
    save(child / t.BOUNDARY, fake)
    with pytest.raises(ValueError, match="65K development replay"):
        t.inspect(z.parent, child, **dict(z.pins, dev_sha256=sha(child / t.BOUNDARY)))
    (child / t.BOUNDARY).write_bytes(originals[t.BOUNDARY])
    previous = originals["cost.jsonl"].splitlines(keepends=True)
    (child / "cost.jsonl").write_bytes(b"".join(previous[:-1]))
    with pytest.raises(ValueError, match="terminal billing"):
        t.inspect(z.parent, child, **z.pins)
    (child / "cost.jsonl").write_bytes(originals["cost.jsonl"])
    (child / t.CHECKPOINT).write_bytes(b"tampered weights")
    with pytest.raises(ValueError, match="optimizer file"):
        t.inspect(z.parent, child, **z.pins)


def test_cpu_mock_of_driver_never_requests_a_different_cap(z, tmp_path, monkeypatch):
    from .. import __main__ as cli

    plan = tmp_path / "new-plan.json"
    args = SimpleNamespace(
        parent=z.parent,
        child=z.child,
        out=tmp_path / "observer",
        data=z.data,
        plan=plan,
        plan_sha256=c.digest(z.plan),
        **z.pins,
    )
    cli.prepare(args)
    assert read(plan) == z.plan
    for key, value in dict(WORLD_SIZE=8, LOCAL_WORLD_SIZE=8, RANK=0, LOCAL_RANK=0).items():
        monkeypatch.setenv(key, str(value))
    calls = []
    # No driver query or real process group is made.
    for key in (
        "set_device",
        "set_per_process_memory_fraction",
        "reset_peak_memory_stats",
        "synchronize",
    ):
        monkeypatch.setattr(torch.cuda, key, lambda *a: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d: "H100 synthetic")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(worker.dist, "init_process_group", lambda backend, timeout: None)
    monkeypatch.setattr(worker.dist, "destroy_process_group", lambda: None)
    monkeypatch.setattr(worker.qualification, "memory", lambda d: measurement(z.ctx)["memory"])
    original = worker.model_for_measurement
    monkeypatch.setattr(
        worker,
        "model_for_measurement",
        lambda parent, child, plan, device: original(parent, child, plan, torch.device("cpu")),
    )

    def score(m, r, recipe, width, retrieve):
        calls.append((width, retrieve))
        return z.report

    monkeypatch.setattr(worker.train, "evaluate_dev", score)
    worker.run(args)
    assert calls == [(131072, True)]
    args.complete_sha256 = sha(args.out / "complete.json")
    cli.readback(args)
    assert read(args.out / "aggregate.json")["passed"]
    # A stale plan is rejected before any model or panel access.
    args.plan_sha256 = "f" * 64
    with pytest.raises(ValueError, match="plan digest"):
        worker.run(args)
    assert calls == [(131072, True)]

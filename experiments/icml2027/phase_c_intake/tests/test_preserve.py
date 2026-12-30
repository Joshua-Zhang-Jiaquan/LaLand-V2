"""Synthetic report inputs only. The scheduler and hardware in fakes are inert."""

import math

import pytest
from evaluation.long_context import digest
from ops import controller as ops
from phase_c_intake import evidence, operator, preserve

from . import fakes


def setup(tmp_path, mp):
    z = fakes.setup(tmp_path, mp)
    mp.setattr(evidence, "preservation", preserve.preservation)
    z.report = z.private / "screen/reports" / (fakes.SINGLE + ".json")
    screen = ops.read(z.report)
    for filename in ("run.json", "profile-16384.json", "cost-profile-16384.json"):
        fakes.save(z.run / filename, {})
    z.samples = z.ledger / "001/gpu.csv"
    z.samples.write_bytes(b"synthetic screen telemetry")
    z.replay = z.run / "replay-16384.json"
    fakes.save(z.replay, screen["profiles"][0]["replay"])

    def rows(run, step):
        assert run == z.run
        return [
            dict(step=i, hours=i / 100, dev=1.0, dev_metric="causal")
            for i in range(128, step + 1, 128)
        ]

    def rollup(run, step):
        assert run == z.run
        return dict(
            step=step,
            intervals=screen["intervals"] + [dict(last=i) for i in range(640, step + 1, 128)],
        )

    def research(private, name):
        assert private == z.private and name == fakes.SINGLE
        step = ops.read(z.run / "latest.json")["step"]
        assert step in (512, 2048)
        return screen if step == 512 else rollup(z.run, step)

    mp.setattr(preserve.report, "history", rows)
    mp.setattr(preserve.report, "rollup", rollup)
    mp.setattr(preserve.linear, "research", research)
    for row in rows(z.run, 512):
        fakes.save(z.run / f"dev-{row['step']}.json", row)
    return z


def advance(z, *pauses):
    key = fakes.preview(z)
    sent = operator.execute(**z.kw, operation=key, dispatch=True)
    work = z.ledger / sent["operation"]["attempt"]
    fakes.close(work, sent["receipt"]["job"])
    (work / "gpu.csv").write_bytes(b"new synthetic samples")
    fakes.history(z, z.arm, pauses)
    for i in range(sent["operation"]["step"] + 1, pauses[-1] + 1):
        if i % 128 == 0:
            fakes.save(z.run / f"dev-{i}.json", dict(hours=i / 100))
    return sent["operation"]["preserved"]


def test_missing_inputs_never_enter_the_queue(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    key = fakes.preview(z)
    for path in (z.replay, z.run / "dev-256.json", z.samples):
        original = path.read_bytes()
        path.unlink()
        with pytest.raises(ValueError):
            operator.execute(**z.kw, operation=key, dispatch=True)
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="stale"):
            operator.execute(**z.kw, operation=key, dispatch=True)
        path.write_bytes(original)
    assert "CreateJob" not in z.calls


def test_changed_records_before_first_approval(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    fakes.save(z.replay, dict(step=2))
    with pytest.raises(ValueError, match="replay"):
        fakes.preview(z)
    original = ops.read(z.report)
    fakes.save(z.replay, original["profiles"][0]["replay"])
    path = z.run / "dev-128.json"
    fakes.save(path, dict(hours=0.25))
    with pytest.raises(ValueError, match="clock"):
        fakes.preview(z)
    fakes.save(path, dict(hours=1.28))
    monkeypatch.setattr(preserve.linear, "research", lambda *a: dict(original, params=5))
    with pytest.raises(ValueError, match="unreproducible"):
        fakes.preview(z)


def test_paused_prefix_and_new_interval(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    base = advance(z, 640)
    old = z.run / "dev-256.json"
    old.write_bytes(old.read_bytes() + b" ")
    with pytest.raises(ValueError, match="unreviewed"):
        fakes.preview(z)
    old.write_bytes(old.read_bytes()[:-1])
    next_report = z.run / "dev-640.json"
    report_bytes = next_report.read_bytes()
    next_report.unlink()
    with pytest.raises(ValueError):
        fakes.preview(z)
    next_report.write_bytes(report_bytes)
    after = operator.execute(**z.kw, name=fakes.SINGLE)["operation"]["preserved"]
    assert preserve.prefix(after, 512, 1) == base
    assert after[str(next_report.relative_to(z.private))] == ops.digest(next_report)
    assert len(after) == len(base) + 2
    assert z.calls.count("CreateJob") == 1


def test_off_grid_pause_and_terminal(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    step = math.ceil(z.proposal["clock"]["target_hours"] * 100)
    assert step % 128
    base = advance(z, step)
    paused = advance(z, step, 2048)
    terminal = operator.execute(**z.kw, name=fakes.SINGLE, terminal=True)
    files = terminal["evidence"]["preserved"]
    assert digest(terminal["evidence"]) == terminal["evidence_sha256"]
    assert preserve.prefix(files, step, 2) == paused
    assert preserve.prefix(files, 512, 1) == base
    assert f"results/{fakes.SINGLE}/dev-{step}.json" not in files
    z.samples.write_bytes(b"changed")
    with pytest.raises(ValueError, match="unreviewed"):
        operator.execute(**z.kw, name=fakes.SINGLE, terminal=True)


def test_require_cost_pin_development_and_canonical_inputs(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    screen = z.proposal["shortlist"]["screens"][fakes.SINGLE]
    meta = z.run / "step-000512.json"
    original = ops.read(meta)
    fakes.save(meta, dict(original, cost_steps={"1.0": 100}))
    with pytest.raises(ValueError, match="missing or noncausal"):
        preserve.preservation(z.private, fakes.SINGLE, screen, 512)
    fakes.save(meta, original)
    other = z.samples.with_name("other.csv")
    z.samples.rename(other)
    z.samples.symlink_to(other)
    with pytest.raises(ValueError, match="redirected"):
        preserve.preservation(z.private, fakes.SINGLE, screen, 512)

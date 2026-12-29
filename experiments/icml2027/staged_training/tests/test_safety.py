"""Adversarial stage checks use bounded CPU tensors or shape-only meta tensors."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from long_dev131 import contract as preflight
from long_training import contract as c, evidence as ev, policy
from training import config, execution, train
from staged_training import contract as ct, evidence as proof, worker


@pytest.mark.parametrize("width", ct.WIDTHS)
def test_dense_arithmetic_uses_actual_width(width):
    s = ct.Stage(width)
    cfg = dict(family="dense", layers=28, d_model=512)
    segment = 4096
    plan = dict(width=width, execution=dict(segment=segment))
    ops = {}
    for phase, factor in (("forward", 4), ("backward", 10)):
        base = 28 * 512 * 2 * factor
        ops[phase] = {
            "aten.attention.lower_right.bfloat16": dict(
                matrix_flops=width * (width + 1) // 2 * base,
                fused_attention_rectangle_flops=width * (width + segment) // 2 * base,
                calls=28 * 2 * (width // segment),
            )
        }
    row = dict(width=width, batch=16, seconds=2.0)
    work = execution.combine([dict(ops=ops)] * 8, s.replay, row, row)
    checks = dict(
        values=10,
        max_abs=0.0,
        loss_differences=dict.fromkeys(ev.ERRORS, 0.0),
        gradient_values=4,
        gradient_max_abs=0.0,
        tolerance_used=0.0,
        peak_board_fraction=0.8,
    )
    replay = dict(
        step=s.replay, execution_sha256="a" * 64, plan_sha256=c.digest(plan), checks=[checks] * 8
    )
    proof.replay_check(replay, work, cfg, plan)
    with pytest.raises(ValueError, match="dense"):
        proof.replay_check(replay, work, dict(cfg, layers=29), plan)
    changed = deepcopy(replay)
    changed["checks"][0]["peak_board_fraction"] = ev.LIMIT
    with pytest.raises(ValueError, match="gradient or memory"):
        proof.replay_check(changed, work, cfg, plan)


def test_meta_teacher_and_control_sources(monkeypatch):
    student = config.Recipe(
        id="student",
        model="research",
        steps=11778,
        teacher_sha256="a" * 64,
        architecture=dict(
            refinement="diffusion",
            location="persistent",
            rounds=2,
            supervision="none",
            retrieval="lexical",
        ),
    )
    control = config.Recipe(
        id="control", model="controls", steps=11778, architecture=dict(family="dense")
    )
    with torch.device("meta"):
        for recipe in (student, control):
            schedule = policy.Schedule(**ct.Stage(262144).stream(recipe), chunk=0)
            m = policy.build(recipe, schedule)
            assert all(t.is_meta for t in (*m.parameters(), *m.buffers()))
            assert m.state_dict().keys() == recipe.build().state_dict().keys()
    assert config.identity(student.model) != config.identity(control.model)
    assert ct.sources()["frozen"] == preflight.DEPENDENCIES
    monkeypatch.setattr(preflight, "DEPENDENCIES", "0" * 64)
    with pytest.raises(ValueError, match="changed"):
        ct.sources()


def test_peer_failure_and_bad_receipt(monkeypatch, tmp_path):
    monkeypatch.setattr(train, "gather", lambda value: [None] * 7 + ["OSError"])
    with pytest.raises(ValueError, match="peer"):
        worker.local_check(lambda: 42)
    with pytest.raises(ZeroDivisionError):
        worker.local_check(lambda: 1 / 0)
    with pytest.raises(ValueError, match="overlap"):
        ct.Layout(tmp_path, tmp_path / "child", tmp_path / "probe", tmp_path / "new").protect()
    with pytest.raises(ValueError, match="stream"):
        ct.Stage(131072).stream(SimpleNamespace(stream={"131072": [65536, 1]}))
    with pytest.raises(ValueError, match="truncated"):
        (tmp_path / "training.jsonl").write_bytes(b"{}")
        proof.ledger(tmp_path, 1, "d" * 64, 1.0)


def test_failed_second_check_holds_and_missing_check_cannot_advance(tmp_path, monkeypatch):
    from confirmation.tests.test_stages import report

    refs = [report(n) for n in (16384, 16384, 65536, 131072)]
    monkeypatch.setattr(worker, "primary", lambda fn: fn())
    events = []

    def measure(model, root, recipe, n, retrieve):
        events.append(n)
        return report(n, fail="net" if n == 131072 else None)

    monkeypatch.setattr(train, "evaluate_dev", measure)
    stage = ct.Stage(262144)
    w = SimpleNamespace(
        s=stage,
        chain=SimpleNamespace(reports=refs),
        state=dict(best={}),
        model=None,
        recipe=None,
        root=None,
        out=tmp_path,
        device=torch.device("cpu"),
    )
    main = worker.Worker.development(w, stage.last, {}, True)
    assert main["promotion"] is False and w.state["blocked"] == stage.last
    assert (tmp_path / "gate-131072-11650.json").exists() and events == [262144, 131072]
    # A failed primary gate never triggers the extra measurement.
    events.clear()
    monkeypatch.setattr(train, "evaluate_dev", lambda *_: report(262144, fail="qa"))
    assert not worker.Worker.development(w, stage.last, {}, True)["promotion"]
    assert not events

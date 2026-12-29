"""Exercise the admitted worker with a 3×3 CPU network and generated inputs."""

from types import SimpleNamespace

import pytest

from confirmation_schedule import plan
from confirmation_training import gates, worker
from confirmation_training.binding import bind
from confirmation_training.tests import test_timeline as small
from long_training.tests import test_resume as tiny
from transfer_ops import train
from transfer_training import receipts
from transfer_training.tests.test_timeline import _mini_setup, d


def test_unchanged_native_writer_and_profile_restart(tmp_path, monkeypatch):
    try:
        ctx = _mini_setup(monkeypatch)
        run = ctx.run(ctx.packet["intent"]["runs"]["45"]["candidate"])
        monkeypatch.setattr(small, "admission", SimpleNamespace(pack=receipts._pack))
        monkeypatch.setattr(small, "receipts", receipts)
        setup = bind(
            small.simulation,
            packet=lambda _: None,
            registration=lambda _: SimpleNamespace(run=lambda _: run),
        )
        # The genuine adapter is responsible for admitting a transfer rather than a confirmation.
        original = worker.Worker
        monkeypatch.setattr(worker, "Worker", train.TransferWorker)
        monkeypatch.setattr(tiny, "RECIPE", run.recipe)
        x = setup(tmp_path, monkeypatch)
        stage = gates.Stage(16384)
        first = x.prepare(stage)
        x.stop.add(1)
        start = x.launch(first)
        assert start["step"] == 1 and start["status"] == "paused"
        (x.paths.parent16 / "pause").unlink()
        with pytest.raises(ValueError):
            receipts.verify(x.paths, run, first, d(first))
        grant = x.prepare(stage, start["checkpoint_sha256"])
        assert grant["start"] == 2
        outcome = x.launch(grant)
        assert outcome["step"] == 120 and outcome["status"] == "profile"
        assert outcome["receipt_sha256"] and outcome["measured_positions_per_second"] > 0
        with pytest.raises(ValueError):
            x.prepare(stage, outcome["checkpoint_sha256"], qualification=d("unknown"))
        last = x.prepare(
            stage, outcome["checkpoint_sha256"], qualification=outcome["receipt_sha256"]
        )
        assert last["start"] == 121 and last["until"] == 8834
        assert train.TransferWorker.update is original.update
        assert train.TransferWorker.admit.__code__ is original.admit.__code__
        assert worker.admission is not receipts
    finally:
        plan.order_id.cache_clear()


def test_frozen_teacher_requires_release_and_matching_sidecar(tmp_path, monkeypatch):
    import torch
    from campaign import matrix
    from data import sha
    from ops import controller as ops
    from training import config
    from transfer_ops import mission

    teacher = tmp_path / matrix.TEACHER
    teacher.parent.mkdir(parents=True)
    meta = dict(
        step=128,
        inventory=config.INVENTORY,
        long_dev=config.LONG_DEV,
        recipe=dict(model="research"),
    )
    torch.save(dict(meta=meta, model=dict(visible=torch.ones(3))), teacher)
    pin = sha(teacher)
    monkeypatch.setattr(matrix, "TEACHER_DIGEST", pin)
    arm = SimpleNamespace(recipe=SimpleNamespace(teacher_sha256=pin))
    with pytest.raises(ValueError):
        mission.teacher(tmp_path, arm)
    side = teacher.with_suffix(".json")
    ops.save(side, dict(meta, sha256=pin))
    assert mission.teacher(tmp_path, arm) == teacher
    ops.save(side, dict(meta, sha256=pin, wrong=True))
    with pytest.raises(ValueError, match="wrong teacher receipt"):
        mission.teacher(tmp_path, arm)
    ops.save(side, dict(meta, sha256=pin, step=512))
    with pytest.raises(ValueError):
        mission.teacher(tmp_path, arm)
    arm.recipe.teacher_sha256 = None
    assert mission.teacher(tmp_path, arm) is None

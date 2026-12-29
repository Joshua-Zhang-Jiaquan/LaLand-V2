"""Target checks, measured profile selection and research API smoke tests."""

from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from data import read, release, sha
from model import LaLaLanD, tiny
from torch.nn.parallel import DistributedDataParallel as DDP

from training import execution, store, train
from training.config import INVENTORY, LONG_DEV, STARTS, STEPS, Recipe
from training.qualification import prefer, replay_check, sample, summarize
from training.targets import Targets, evidence, load_teacher


def test_annotated_pages():
    link = dict(evidence=[16, 48], query_start=119, answer=[128, 132])
    update = dict(task="update", answers=[[128, 132]], annotations=[link])
    related = dict(update, task="related")
    plain = dict(task="plain", answers=[])
    span = dict(slot=3, task="span", answers=[[128, 132]])
    tag = dict(task="span", links=[dict(evidence=[16], query_start=128, answer=[137, 141])])
    pages = evidence([plain, span, update, related], 160, {3: tag})
    assert pages.shape == (4, 5, 2)
    assert (pages[:, :4, :] == -1).all()
    assert pages[:, 4, :].tolist() == [[-1, -1], [1, -1], [3, -1], [1, 3]]
    for wrong in (dict(evidence=[16, 128]), dict(answer=[96, 100]), dict(evidence=[48, 16])):
        with pytest.raises(ValueError):
            evidence([dict(update, annotations=[dict(link, **wrong)])], 160, {})


def test_teacher(tmp_path):
    path = tmp_path / "teacher.pt"
    m = LaLaLanD(tiny(True))
    meta = dict(
        config=asdict(m.cfg), inventory=INVENTORY, long_dev=LONG_DEV, recipe={"model": "legacy_b"}
    )
    store.publish(path, m, train.optimizer(m, False), dict(meta, step=128))
    student = SimpleNamespace(cfg=SimpleNamespace(**asdict(m.cfg), teacher_dim=0))
    recipe = Recipe(
        id="latent",
        steps=512,
        model="research",
        architecture=dict(refinement="diffusion"),
        teacher_sha256=sha(path),
    )
    rng = torch.get_rng_state()
    t = load_teacher(path, recipe, student, torch.device("cpu"))
    torch.testing.assert_close(torch.get_rng_state(), rng)
    assert not t.training
    for actual, expected in zip(t.parameters(), m.parameters(), strict=True):
        torch.testing.assert_close(actual, expected)
        assert not actual.requires_grad
    with pytest.raises(ValueError, match="digest"):
        load_teacher(path, replace(recipe, teacher_sha256="0" * 64), student, torch.device("cpu"))
    with pytest.raises(ValueError, match="teacher"):
        replace(recipe, teacher_sha256=None)


def test_stage_profiles():
    for stage, first in enumerate(STARTS):
        _, width, b = STEPS[first - 1]
        rows = [
            dict(
                step=i,
                width=width,
                batch=b,
                hours=i * 0.01,
                seconds=2,
                throughput=width * b / 2,
                peak_board_fraction=0.945,
                board_gib=75,
                reserved_gib=74,
                mean_board_fraction=0.92,
                mean_gpu_busy=0.95,
                objective=4.0,
                denoise=3.9,
                answers=4.3,
                router=0.2,
                state_loss=0.0,
                grad=0.01,
            )
            for i in range(first, first + 120)
        ]
        s = summarize(rows, stage)
        assert s["first"] == first + 20 and s["last"] == first + 119
        assert s["trainer_hours"] == pytest.approx(1.0)
        assert s["training_throughput"] == width * b / 2
        slow = dict(s, training_throughput=92.0)
        close = dict(s, training_throughput=95.0)
        fast = dict(s, training_throughput=100.0, mean_board_fraction=0.85)
        assert prefer([fast, close]) == close
        assert prefer([fast, slow]) == fast
        assert prefer([fast, dict(close, mean_gpu_busy=None)]) == fast
        rows[-1]["grad"] = float("nan")
        with pytest.raises(ValueError, match="profile"):
            summarize(rows, stage)


def test_replay_rejection():
    metrics = dict(grad=0.1, answers=5.0, router=2.0, objective=4.0, denoise=4.0, state_loss=0.0)
    vec = torch.arange(4.0)
    assert replay_check(metrics, metrics, vec, vec)["max_abs"] == 0
    with pytest.raises(ValueError, match="replay"):
        replay_check(metrics, dict(metrics, grad=0.2), vec, vec)
    with pytest.raises(ValueError, match="weights"):
        replay_check(metrics, metrics, vec, vec + 0.1)


def mock_rows(root):
    rng = np.random.default_rng(7)
    rows = []
    for j in range(16):
        if j % 8 in (2, 6):
            start = 128 if j % 8 == 2 else 96
            answer = [start, start + 4]
            link = dict(answer=answer, query_start=start - 8, evidence=[16])
            rows.append(dict(task="span", answers=[answer], annotations=[link]))
        else:
            rows.append(dict(task="plain", answers=[]))
    path = root / "screen"
    path.mkdir()
    rng.integers(0, 96, size=(16, 288), dtype="<u4").tofile(path / "tokens.u32")
    release(path, rows, 288)


def integration(rank, store_url, root, research):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=store_url)
    cpu = torch.device("cpu")
    try:
        if research:
            from architecture import build_model, preset

            bundle = train.Bundle(root / "screen")
            frozen = LaLaLanD(tiny(True)).eval().requires_grad_(False)
            with patch("training.targets.screen_tags", return_value={}):
                for opts in [
                    dict(
                        memory="gated",
                        retrieval="indexed",
                        supervision="both",
                        location="persistent",
                        refinement="deterministic",
                        rounds=2,
                    ),
                    dict(
                        memory="write",
                        retrieval="exhaustive",
                        supervision="evidence",
                        refinement="diffusion",
                        rounds=2,
                        decoder="ar",
                        hierarchy=False,
                    ),
                    dict(
                        memory="gated",
                        retrieval="indexed",
                        supervision="both",
                        copy_dim=64,
                        decoder="diffusion",
                        refinement="deterministic",
                        rounds=2,
                    ),
                    dict(
                        memory="additive",
                        retrieval="exhaustive",
                        supervision="evidence",
                        copy_dim=64,
                        decoder="ar",
                        refinement="none",
                    ),
                ]:
                    t = frozen if opts["refinement"] == "diffusion" else None
                    recipe = Recipe(
                        id="integration",
                        model="research",
                        steps=2,
                        policy=[1, 32, 32],
                        architecture=opts,
                        teacher_sha256="f" * 64 if t else None,
                    )
                    student = build_model(preset("tiny", **opts))
                    extra = Targets(student.cfg, t, root)
                    net = DDP(student, gradient_as_bucket_view=True, broadcast_buffers=False)
                    opt = train.optimizer(student, False)
                    for i in range(2):
                        trace = execution.Trace(cpu)
                        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                            metrics = train.update(
                                net, opt, bundle, 8 * i, 288, 8, i + 1, cpu, recipe, extra, trace
                            )
                        if opts.get("copy_dim"):
                            assert student.copy_head.gate.bias.grad is not None
                            assert student.copy_head.gate.bias.grad.abs().sum().item() > 0
                        costs = trace.finish(net, opt, t)
                        counts = execution.reduce_ops([costs])
                        assert counts["total"]["matrix_flops"] > 0
                        assert (counts["phases"]["targets"]["matrix_flops"] > 0) == (t is not None)
                        assert metrics["grad"] > 0 and (metrics["state_loss"] > 0) == (
                            t is not None
                        )
                        assert torch.isfinite(sample(net, opt)).all()
            return
        steps = ((0, 288, 8),) * 2
        digest = sha(root / "screen" / "release.json")
        recipe = Recipe(id="resume", steps=2, policy=[1, 32, 32], pin_hours=[1e-9])

        class TinyModel(LaLaLanD):
            def owners(self):
                return dict(H=99511040, L=100124800)

        with (
            patch.object(train, "STEPS", steps),
            patch.object(store, "STEPS", steps),
            patch.object(train, "bundles", return_value=[(1, 288, 8, 2)]),
            patch.object(train, "releases", return_value={"screen": digest}),
            patch.object(Recipe, "build", lambda _: TinyModel(tiny(True))),
        ):
            uninterrupted = root / "full"
            interrupted = root / "resume"

            def run(out):
                c = store.Charge(out, 2) if rank == 0 else None
                status = train.run(recipe, root, out, cpu, c)
                dist.barrier()
                return status

            assert run(uninterrupted) == "complete"
            assert run(interrupted) == "paused at checkpoint"
            if not rank:
                assert read(interrupted / "latest.json")["step"] == 1
                (interrupted / "pause").unlink()
            dist.barrier()
            assert run(interrupted) == "complete"

            def final(out):
                return torch.load(out / "step-000002.pt", weights_only=True, map_location="cpu")

            full, restored = final(uninterrupted), final(interrupted)
            for key in ("model", "optimizer"):
                torch.testing.assert_close(full[key], restored[key], atol=0, rtol=0)
            assert restored["meta"]["cost_steps"] == {"1e-09": 1}
            proof = read(interrupted / "replay-288.json")
            assert proof["checks"][0]["max_abs"] == 0
            meter = interrupted / "execution-288.json"
            assert (
                sha(meter)
                == proof["execution_sha256"]
                == restored["meta"]["replays"]["0"]["execution_sha256"]
            )
            costs = read(meter)
            assert costs["positions"] == 8 * 288 and costs["world"] == 2
            assert costs["total"]["matrix_flops"] == sum(
                w["matrix_flops"] for w in costs["workers"]
            )
            # DDP may rebuild buckets on update 2 of a continuous run. Its broadcast,
            # view and copy calls differ from the first update after a restart.
            ordinary = read(uninterrupted / "execution-288.json")
            for field in execution.FIELDS[1:]:
                assert costs["total"][field] == ordinary["total"][field]
            assert costs["workers"][0]["logical_bytes"] == ordinary["workers"][0]["logical_bytes"]
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("research", [False, True])
def test_recovery_and_research_ddp(tmp_path, research):
    if research:
        pytest.importorskip("architecture")
    mock_rows(tmp_path)
    (tmp_path / "full").mkdir()
    (tmp_path / "resume").mkdir()
    (tmp_path / "resume" / "pause").touch()
    mp.start_processes(
        integration,
        args=((tmp_path / "rendezvous").as_uri(), tmp_path, research),
        nprocs=2,
        start_method="spawn",
    )


def test_copy_recipe_and_old_teacher(tmp_path):
    arch = pytest.importorskip("architecture")
    recipe = Recipe(id="copy", steps=128, model="research", architecture={"copy_dim": 64})
    for width in (0, 64):
        assert replace(recipe, architecture={"copy_dim": width}).architecture["copy_dim"] == width
    for width in (True, False, 64.0, "64", -1, 1, 32, 128):
        with pytest.raises(ValueError, match="copy_dim"):
            replace(recipe, architecture={"copy_dim": width})
    with pytest.raises(ValueError, match="retrieved"):
        replace(recipe, architecture={"copy_dim": 64, "retrieval": "none"})
    with pytest.raises(ValueError, match="outside protocol"):
        replace(recipe, model="controls", architecture={"family": "sparse", "copy_dim": 64})
    disabled = arch.build_model(arch.preset("tiny"))
    assert disabled.cfg.copy_dim == 0 and disabled.copy_head is None
    path = tmp_path / "old-teacher.pt"
    cfg = asdict(disabled.cfg)
    cfg.pop("copy_dim")
    meta = dict(
        config=cfg, inventory=INVENTORY, long_dev=LONG_DEV, recipe={"model": "research"}, step=128
    )
    store.publish(path, disabled, train.optimizer(disabled, False), meta)
    latent = replace(
        recipe, architecture=dict(refinement="diffusion", copy_dim=64), teacher_sha256=sha(path)
    )
    student = arch.build_model(arch.preset("tiny", **latent.architecture))
    teacher = load_teacher(path, latent, student, torch.device("cpu"))
    assert teacher.copy_head is None
    torch.testing.assert_close(disabled.state_dict(), teacher.state_dict())

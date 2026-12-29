"""Generated tensors only. No real 1B weights or accelerator allocation."""

from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from dataclasses import asdict
import gc

import pytest
import torch

import architecture
from confirmation_training import runtime
from long_training import contract as c, policy
from model import tiny
from training import config, objective, targets, train
from transfer_readiness import capacity
from transfer_qualify import fixture, protocol as p, scratch, worker


def test_generator_addresses_and_payloads():
    assert fixture.identity() == p.INPUT
    data = fixture.bundle()
    match = fixture.hash_rows(data, 1)
    for step in (1, 120):
        rows = data.rows[(step - 1) * 32 : step * 32]
        batch = objective.Batch.from_rows(rows, 16384)
        assert batch.labels == 512 and batch.plain == 24
        assert fixture.addresses()[step - 1] == runtime.address(capacity.SCHEDULE, data.part, step)
        for packed in (True, False):
            groups = [objective.placements(rows, i, 8, packed) for i in range(8)]
            assert sorted(j for worker in groups for group in worker for j in group) == list(
                range(32)
            )
            assert all(len(worker) == (1 if packed else 4) for worker in groups)
        assert int((targets.evidence(rows, 16384, {}) >= 0).sum()) == 128
    data.rows[0]["changed"] = 1
    assert fixture.hash_rows(data, 1) != match


class TinyRecipe(config.Recipe):
    def build(self):
        return architecture.build_model(
            architecture.preset(
                "tiny",
                encoder_layers=1,
                denoiser_layers=1,
                retrieval="indexed",
                supervision="evidence",
                copy_dim=64,
                refinement="diffusion",
                location="persistent",
                rounds=2,
                teacher_dim=32,
            )
        )


def test_minimal_update_trace_restart_and_rng(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("no training file access")

    monkeypatch.setattr(targets, "screen_tags", forbidden)
    monkeypatch.setattr(targets, "load_teacher", forbidden)
    dev = torch.device("cpu")
    _, large = capacity.recipes("24-latent-persistent")
    recipe = TinyRecipe(**asdict(large))
    schedule = policy.schedule(recipe, {"mode": "stream"})
    assert schedule.segment == 4096 and schedule.group == 16
    student = runtime.student(recipe, capacity.SCHEDULE, schedule, dev)
    before = torch.get_rng_state()
    teacher = fixture.generated_teacher(dev, tiny(True))
    assert torch.equal(before, torch.get_rng_state())
    target = fixture.SyntheticTargets(student.cfg, teacher)
    opt = train.optimizer(student, False)
    data = fixture.Generated(width=128, vocabulary=96)

    def run(step, packed):
        for group in opt.param_groups:
            group["lr"] = recipe.lr(step, c.TOKENS[step])
        opt.zero_grad(set_to_none=True)
        batch = objective.Batch.from_rows(data.rows[:4], 128)
        for idx in objective.placements(data.rows[:4], 0, 1, packed):
            x, a = zip(*(data.get(j) for j in idx), strict=True)
            ids, labels = (torch.stack([torch.from_numpy(v) for v in arr]) for arr in (x, a))
            options = [
                architecture.corruption(
                    ids[i : i + 1],
                    labels[i : i + 1],
                    capacity.SCHEDULE.row_key("corruption", step, j),
                )
                for i, j in enumerate(idx)
            ]
            rows = (ids, *(torch.cat(item) for item in zip(*options, strict=True)))
            seeds = [capacity.SCHEDULE.row_key("latent", step, j) for j in idx]
            kw = target(data, idx, rows, seeds)
            assert not kw["teacher"].requires_grad
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                out = student(
                    *rows, **kw, policy=(1, 32, 0) if packed else None, segment=64, group=1
                )
                loss, _ = objective.combine(out, labels.any(1), batch, recipe, 1)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        return scratch.stamp(student, opt)

    first = run(1, True)
    meta = dict(slot="candidate-packed", step=1)
    tmp_path.chmod(0o700)
    slot = scratch.Scratch(tmp_path, "candidate-packed")
    slot.acquire()
    try:
        rng = [scratch.random_state(dev) for _ in range(8)]
        blob = slot.save(student, opt, meta, rng)
        payload = capacity.accounting(student)["checkpoint_tensor_bytes"]

        def restore(proof=blob, metadata=meta):
            scratch.restore(
                slot.slot, proof, student, opt, recipe, metadata, 0, dev, tensor_bytes=payload
            )

        observed = run(2, False)
        assert observed != first
        torch.rand(10)
        with pytest.raises(ValueError):
            restore(metadata=dict(meta, slot="control-packed"))
        with pytest.raises(ValueError):
            restore(proof=dict(blob, sha256=c.digest("tampered")))
        restore()
        assert torch.equal(torch.get_rng_state(), rng[0]["cpu"])
        assert scratch.stamp(student, opt) == first
        slot.drop()
        assert run(2, False) == observed
        assert all(t.grad is None for t in teacher.parameters())
    finally:
        slot.close()
    assert not (slot.slot / scratch.SNAPSHOT).exists()
    gc.collect()


@pytest.mark.parametrize("label", ["17-lexical", "24-latent-persistent", "34-dense"])
def test_shape_only_real_arm(label):
    arm = capacity.arm(label)
    for mode in p.MODES:
        r = worker.recipe_for(arm, mode)
        assert r.policy == ([1, 1024, 60] if mode == "packed" else None)
        schedule = policy.schedule(r, {"mode": "stream"})
        with torch.device("meta"):
            net = policy.build(r, schedule)
        assert c.digest(asdict(net.cfg)) == arm["config_sha256"]
        assert capacity.accounting(net).items() <= arm["memory"].items()
        assert net.cfg.text_vocab == fixture.VOCAB


def test_native_update_path_and_all_rank_placement(monkeypatch):
    """Replay the native wrapper on full rows with local stand-ins for DDP and logits.

    Record every clean/corrupted input. Packed and streamed calls must consume
    the same exact trajectory across ranks, even though their placements differ.
    """
    arm = capacity.arm("17-lexical")
    data = fixture.bundle()
    monkeypatch.setattr(worker, "local_check", lambda fn: fn())
    monkeypatch.setattr(train.dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(train.dist, "barrier", lambda: None)
    monkeypatch.setattr(train.dist, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(train, "memory", lambda dev: dict(peak_board_fraction=0.10))
    target = fixture.SyntheticTargets(SimpleNamespace(supervision="none", refinement="none"), None)
    signatures = {mode: {} for mode in p.MODES}

    class Recorder(torch.nn.Module):
        def __init__(self, mode):
            super().__init__()
            self.offset = torch.nn.Parameter(torch.tensor(1.0))
            self.mode = mode
            self.calls = []
            self.skip = False

        @contextmanager
        def no_sync(self):
            self.skip = True
            try:
                yield
            finally:
                self.skip = False

        def forward(self, *rows, seeds, **opts):
            self.calls.append((len(seeds), self.skip, opts))
            result = signatures[self.mode]
            for index, key in enumerate(seeds):
                assert key not in result
                h = sha256()
                for r in rows:
                    h.update(r[index].contiguous().numpy().tobytes())
                result[key] = h.hexdigest()
            ce = self.offset.expand(len(seeds))
            return ce, ce * 0, ce * 0

    for mode in p.MODES:
        packed = mode == "packed"
        for rank in range(8):
            monkeypatch.setattr(train.dist, "get_rank", lambda: rank)
            trial = worker.Trial.__new__(worker.Trial)
            trial.net = Recorder(mode)
            trial.opt = train.optimizer(trial.net, False)
            trial.data, trial.targets = data, target
            trial.recipe = worker.recipe_for(arm, mode)
            trial.device = torch.device("cpu")
            trial.sender = runtime.Update(capacity.SCHEDULE, rank)
            trial.budget = SimpleNamespace(check=lambda: None)
            row = trial.advance(2)
            assert row["answer_count"] == 512 and row["input_sha256"] == fixture.addresses()[1]
            expected = (
                [(4, False, dict(policy=(1, 1024, 60)))]
                if packed
                else [(1, i < 3, dict(policy=None, segment=4096, group=16)) for i in range(4)]
            )
            assert trial.net.calls == expected
    assert signatures["packed"] == signatures["stream"]
    assert sorted(signatures["packed"]) == [
        capacity.SCHEDULE.row_key("latent", 2, i) for i in range(32)
    ]

"""The real objective and optimizer run with synthetic rank placement and tiny students."""

from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch
import architecture
from architecture import refinement
from confirmation_schedule import plan, latent
from confirmation_schedule.runtime import OrderedBundle
from confirmation_schedule.tests.test_schedule import Fake
from long_training import policy
from training import config, train, objective

from confirmation_training import runtime


@pytest.mark.parametrize("location", ["local", "persistent"])
def test_training_philox_does_not_affect_the_teacher_or_evaluation(monkeypatch, location):
    cfg = architecture.preset(
        "tiny",
        retrieval="indexed",
        supervision="none",
        refinement="diffusion",
        location=location,
        rounds=2,
        teacher_dim=16,
    )
    schedule = plan.Schedule("confirmation", 43)
    recipe = config.Recipe(
        id="c24-latent-persistent-s43",
        seed=43,
        model="research",
        steps=8834,
        architecture={"refinement": "diffusion"},
        teacher_sha256="2" * 64,
    )
    monkeypatch.setattr(config.Recipe, "build", lambda self: architecture.build_model(cfg))
    native = refinement.gaussian
    model = runtime.student(
        recipe, schedule, policy.schedule(recipe, {"mode": "stream"}), torch.device("cpu")
    )
    torch.manual_seed(schedule.root("initialization"))
    other = architecture.build_model(cfg)
    assert model.state_dict().keys() == other.state_dict().keys()
    assert all(torch.equal(x, other.state_dict()[k]) for k, x in model.state_dict().items())
    assert (
        model.refiner.target_basis.device.type == "cpu"
        and "refiner.target_basis" not in model.state_dict()
    )
    ids = torch.randint(cfg.text_vocab, (1, 128))
    answer = torch.zeros_like(ids, dtype=torch.bool)
    rows = (ids, *architecture.corruption(ids, answer, schedule.row_key("corruption", 129, 0)))
    target = torch.randn(1, 128, 16, requires_grad=True)

    def grads(net):
        net.train()
        net.zero_grad(set_to_none=True)
        outputs = net(
            *rows,
            seeds=[schedule.row_key("latent", 129, 0)],
            teacher=target,
            segment=64,
            group=2,
            ck=True,
        )
        loss = outputs[0].sum() / 128 + 0.01 * outputs[3].sum()
        loss.backward()
        assert target.grad is None
        return (loss.detach(), *[p.grad for p in net.parameters() if p.requires_grad])

    observed = grads(model)
    assert refinement.gaussian is native
    with monkeypatch.context() as scoped:
        scoped.setattr(refinement, "gaussian", latent.gaussian)
        expected = grads(other)
    for x, y in zip(observed, expected, strict=True):
        assert torch.equal(x, y) and bool(torch.isfinite(x).all())
    assert refinement.gaussian is native
    with pytest.raises(ValueError, match="registered latent keys"):
        model(*rows, teacher=target, seeds=[42], ck=False)
    assert torch.isfinite(other(*rows, teacher=target, seeds=[42], ck=False)[0]).all()
    with torch.no_grad():
        for a, b in zip(
            model.eval()(*rows, seeds=[42], ck=False),
            other.eval()(*rows, seeds=[42], ck=False),
            strict=True,
        ):
            assert torch.equal(a, b)


class Recorder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.seen = []
        self.sync = 0

    def no_sync(self):
        self.sync += 1
        return nullcontext()

    def forward(self, x, mask, t, weight, **options):
        self.seen.extend(zip(x[:, 0].tolist(), options["seeds"], strict=True))
        ce = self.scale * weight.flatten(1).sum(1)
        return ce, 0 * ce, ce.new_zeros(()), 0 * ce


@pytest.mark.parametrize("start", [1, 129, 8834, 8835])
def test_all_ranks_read_identical_physical_slots_across_native_ar_and_diffusion(
    monkeypatch, start
):
    schedule = plan.Schedule("confirmation", 44)
    data = OrderedBundle(schedule, start, Fake(start))
    width, batch, count = plan.BUNDLES[start]
    step = start + count - 1
    begin = (step - start) * batch
    recipe = config.Recipe(id="c21-local-s44", seed=44, model="research", steps=8834)
    control = replace(
        recipe, id="c34-dense-s44", model="controls", architecture={"family": "dense"}
    )
    monkeypatch.setattr(train.dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(train.dist, "barrier", lambda: None)
    monkeypatch.setattr(train.dist, "all_reduce", lambda *args, **kwargs: None)
    native = train.inputs
    totals = []
    for arm in (recipe, control):
        seen = []
        for rank in range(8):
            monkeypatch.setattr(train.dist, "get_rank", lambda: rank)
            net = Recorder()
            opt = train.optimizer(net, False)

            def extra(view, indices, rows, seeds):
                for i, index in enumerate(indices):
                    assert view is data
                    assert rows[0][i, 0] == data.part.indices[index] + 1
                    assert seeds[i] == schedule.row_key("latent", step, index - begin)
                return {"seeds": seeds}

            record = runtime.Update(schedule, rank)(
                net, opt, data, begin, width, batch, step, torch.device("cpu"), arm, extra, None
            )
            assert record["input_sha256"] == runtime.address(schedule, data.part, step)
            assert net.sync == (0 if batch == 32 else 1)
            seen.extend(net.seen)
        totals.append(sorted(seen))
    assert (
        totals[0]
        == totals[1]
        == sorted(
            (data.part.indices[begin + j] + 1, schedule.row_key("latent", step, j))
            for j in range(batch)
        )
    )
    assert train.inputs is native is objective.inputs


def test_frozen_tiny_teacher_checksum_and_targets(tmp_path):
    from dataclasses import asdict
    from data import sha, save
    from training import targets

    source = architecture.preset("tiny", retrieval="none", supervision="none")
    mentor = architecture.build_model(source)
    checkpoint = tmp_path / "teacher.pt"
    record = dict(
        config=asdict(source),
        recipe={"model": "research"},
        inventory=config.INVENTORY,
        long_dev=config.LONG_DEV,
    )
    torch.save(dict(meta=record, model=mentor.state_dict()), checkpoint)
    digest = sha(checkpoint)
    save(checkpoint.with_suffix(".json"), dict(record, sha256=digest))
    cfg = architecture.preset(
        "tiny",
        retrieval="indexed",
        supervision="none",
        refinement="diffusion",
        rounds=2,
        teacher_dim=source.d_model,
    )
    student = architecture.build_model(cfg)
    schedule = plan.Schedule("confirmation", 42)
    runtime.attach_noise(student, schedule)
    recipe = config.Recipe(
        id="c23-latent-s42",
        steps=8834,
        model="research",
        architecture={"refinement": "diffusion"},
        teacher_sha256=digest,
    )
    teacher = targets.load_teacher(checkpoint, recipe, student, torch.device("cpu"))
    extra = targets.Targets(student.cfg, teacher, tmp_path)
    ids = torch.randint(source.text_vocab, (1, 128))
    rows = (
        ids,
        *architecture.corruption(
            ids, torch.zeros_like(ids, dtype=torch.bool), schedule.row_key("corruption", 1, 0)
        ),
    )
    opts = extra(None, [0], rows, [schedule.row_key("latent", 1, 0)])
    assert not opts["teacher"].requires_grad and not teacher.training
    observed = student(*rows, **opts, ck=False)
    altered = student(*rows, **dict(opts, teacher=torch.zeros_like(opts["teacher"])), ck=False)
    assert all(torch.equal(a, b) for a, b in zip(observed[:3], altered[:3]))
    assert not torch.equal(observed[3], altered[3])
    (observed[0].sum() + observed[3].sum()).backward()
    assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())
    with pytest.raises(ValueError, match="teacher digest"):
        targets.load_teacher(
            checkpoint, replace(recipe, teacher_sha256="f" * 64), student, torch.device("cpu")
        )

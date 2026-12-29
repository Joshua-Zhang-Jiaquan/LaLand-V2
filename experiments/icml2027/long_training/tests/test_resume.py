"""Exercise the complete continuation ledger with miniature synthetic updates only."""

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from types import SimpleNamespace

import pytest
import torch
from data import save, read, sha, bundles, bundle_path
from evaluation import development
from training import train, store, execution, qualification
from training.config import Recipe

from long_training import contract as c, evidence as ev, policy, worker
from long_training.__main__ import verify_optimizer

RECIPE = Recipe(
    id="synthetic",
    model="research",
    steps=c.LAST,
    architecture=dict(retrieval="none", supervision="none"),
    answer_weight=0.05,
)
CPU = torch.device("cpu")


@dataclass(frozen=True)
class TinyConfig:
    supervision: str = "none"
    refinement: str = "none"
    retrieval: str = "none"


class Mini(torch.nn.Linear):
    cfg = TinyConfig()

    def __init__(self):
        super().__init__(3, 3)


def update_metrics(step):
    stage, width, batch = c.STEPS[step - 1]
    return dict(
        width=width,
        batch=batch,
        packed=None,
        seconds=2.0,
        throughput=width * batch / 2.0,
        objective=2.0,
        denoise=1.0,
        answers=1.0,
        router=0.0,
        state_loss=0.0,
        background=0.03,
        grad=0.1,
        board_gib=64.0,
        reserved_gib=60.0,
        peak_board_fraction=0.9,
        mean_board_fraction=0.84,
        mean_gpu_busy=None,
        lr=RECIPE.lr(step, c.TOKENS[step]),
        answer_count=9,
    )


def make_dev(width, retrieve=True):
    assert width in (16384, 65536)
    metrics = dict(
        nll=2.0, masked=2.1, first=2.2, accuracy=0.1, first_accuracy=0.1, background=0.01
    )

    def row(domain, i, w):
        return dict(
            domain=domain,
            id=i,
            span=w,
            source=c.digest((domain, i)),
            suffix=c.digest(("suffix", i)),
            tokens=256,
            bytes=512,
            long=metrics,
            short=metrics,
        )

    def trial(domain, i):
        return dict(
            domain=domain,
            id=i,
            span=width,
            source=c.digest((domain, i)),
            gap=width // 2,
            exact=1,
            removed=0,
            latest=0,
            unrelated=0,
            stale=0,
            first=0,
            nll=2.0,
            background=0.1,
            region_hit=1,
            candidate_hit=1,
            shortlist_hit=1,
            hit=1,
        )

    d = development.DOMAINS
    parts = dict(
        rank=0,
        world=1,
        protocol=development.VERSION,
        decoder="diffusion",
        split="development",
        panel=development.PANEL,
        tokenizer=development.TOKENIZER,
        region_metric="shortlist_induced_top4",
        span=width,
        retrieve=retrieve,
        rows=[row(k, i, 16384) for k in d for i in range(64)],
        trials=[trial(k, i) for k in d[:2] for i in range(20)] if retrieve else [],
        constructed=(
            [row(k, i, width) for k in d[:2] for i in range(20)]
            if retrieve and width > 16384
            else []
        ),
    )
    return dict(development.aggregate([parts]), world=8)


def fixture_snapshot(step):
    torch.manual_seed(101)
    m = Mini()
    opt = train.optimizer(m, False)
    for group in opt.param_groups:
        group["lr"] = RECIPE.lr(step, c.TOKENS[step])
    m(torch.ones(2, 3)).square().mean().backward()
    opt.step()
    for state in opt.state.values():
        state["step"].fill_(step)
    return m, opt


def test_optimizer_partial_update_and_moments():
    m, opt = fixture_snapshot(c.BASE)
    original = dict(model=m.state_dict(), optimizer=opt.state_dict())

    def check(x):
        c.optimizer_boundaries(x, m, opt, RECIPE, c.BASE, c.TOKENS[c.BASE])

    check(original)
    for mutate in (
        lambda x: x["optimizer"]["state"][0]["step"].sub_(1),
        lambda x: x["optimizer"]["state"].pop(1),
        lambda x: x["optimizer"]["state"][0].update(exp_avg=torch.tensor(0.0)),
        lambda x: x["optimizer"]["param_groups"][1].update(lr=0.01),
        lambda x: x["optimizer"]["param_groups"][1].update(weight_decay=0.0),
        lambda x: x["model"].update(weight=torch.zeros((2, 2))),
    ):
        trial = deepcopy(original)
        mutate(trial)
        with pytest.raises(ValueError):
            check(trial)


def test_replay_rejects_local_gradient_disagreement_and_memory():
    metric = update_metrics(c.REPLAY)
    sample = (torch.zeros(3), torch.ones(2))
    ev.compare(metric, metric, sample, sample)
    with pytest.raises(ValueError, match="derivative"):
        ev.compare(metric, metric, sample, (sample[0], sample[1] + 0.1))
    with pytest.raises(ValueError, match="headroom"):
        ev.compare(metric, dict(metric, peak_board_fraction=0.968), sample, sample)


def parent_files(parent, root):
    parent.mkdir()
    root.mkdir()
    manifests = {}
    for s, *_ in bundles():
        folder = bundle_path(root, s)
        folder.mkdir()
        save(folder / "release.json", {"fixture": s})
        manifests[folder.name] = sha(folder / "release.json")
    with (parent / "training.jsonl").open("w") as f:
        for step in range(1, c.BASE + 1):
            row = dict(
                step=step,
                stage=0,
                tokens=c.TOKENS[step],
                hours=step / 1000,
                **update_metrics(step),
            )
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    store.append(parent / "cost.jsonl", dict(step=c.BASE, event="checkpoint", hours=9.0))
    report = make_dev(16384)
    save(parent / "dev-128.json", report)
    save(parent / "dev-8834.json", dict(report, promotion=True))
    ops = dict(forward={"aten.mm.float32": dict(matrix_flops=72, calls=1)})
    work = execution.combine(
        [dict(ops=ops) for _ in range(c.WORLD)], 2, update_metrics(2), update_metrics(2)
    )
    log = parent / "execution-16384.json"
    save(log, work)
    sample = dict(values=8, max_abs=0.0, loss_differences=dict.fromkeys(ev.ERRORS, 0.0))
    replay = dict(step=2, checks=[sample] * 8, execution_sha256=sha(log))
    save(parent / "replay-16384.json", replay)
    execution.finalize(parent, qualification.profile(parent, 0), sha(log))
    model, opt = fixture_snapshot(c.BASE)
    meta = dict(
        step=c.BASE,
        tokens=c.TOKENS[c.BASE],
        source=c.identity("research"),
        hours=8.834,
        release_sha256="a" * 64,
        recipe=RECIPE.fixed(),
        world=8,
        seed=RECIPE.seed,
        config=asdict(model.cfg),
        inventory=c.INVENTORY,
        long_dev=c.LONG_DEV,
        screen=manifests["screen"],
        annotations=None,
        data={
            bundle_path(root, i).name: manifests[bundle_path(root, i).name]
            for i, *_ in bundles()
            if i <= c.BASE
        },
        replays={"0": replay},
        best={},
        pins=[],
        cost_steps={},
    )
    store.publish(parent / "step-008834.pt", model, opt, meta)
    return manifests


def tiny_update(net, opt, bundle, begin, n, b, step, device, recipe, extra, trace):
    assert n == 65536 and b == 16 and begin == ((step - c.FIRST) % 128) * 16
    opt.zero_grad(set_to_none=True)
    with execution.section(trace, "forward"):
        loss = net(torch.ones(4, 3)).square().mean()
    with execution.section(trace, "backward"):
        loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return update_metrics(step)


def test_schedule_resume_and_gate(tmp_path, monkeypatch):
    parent, root, out = (tmp_path / n for n in ("parent", "synthetic", "child"))
    out.mkdir()
    manifest = parent_files(parent, root)
    before = {f.name: sha(f) for f in parent.iterdir()}
    expected = before["step-008834.pt"]
    plan = c.parent_plan(parent, expected, {"mode": "stream"})
    with pytest.raises(ValueError, match="checkpoint"):
        c.parent_plan(parent, "0" * 64, {"mode": "stream"})
    monkeypatch.setattr(Recipe, "build", lambda recipe: Mini())
    # Exercise the dry-run loader with a synthetic CPU optimizer in place of fused CUDA.
    real_optimizer = train.optimizer
    monkeypatch.setattr(train, "optimizer", lambda m, fused: real_optimizer(m, False))
    verify_optimizer(parent, RECIPE)
    monkeypatch.setattr(worker, "DDP", lambda m, **kwargs: m)
    monkeypatch.setattr(worker.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(worker.dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(worker.dist, "broadcast_object_list", lambda packet, src: None)
    monkeypatch.setattr(worker.dist, "barrier", lambda: None)
    monkeypatch.setattr(worker.dist, "all_reduce", lambda x, op: None)
    monkeypatch.setattr(train, "consensus", lambda x: x)
    monkeypatch.setattr(train, "gather", lambda x: [x] * 8)
    monkeypatch.setattr(train, "update", tiny_update)
    monkeypatch.setattr(
        worker, "Bundle", lambda path: SimpleNamespace(x=SimpleNamespace(shape=(2048, 65536)))
    )
    monkeypatch.setattr(worker.config, "releases", lambda r: manifest)
    monkeypatch.setattr(worker.config, "archive_digest", lambda: "b" * 64)
    monkeypatch.setattr(
        train, "evaluate_dev", lambda m, r, recipe, n, retrieve: make_dev(n, retrieve)
    )
    monkeypatch.delenv("STOP_EPOCH", raising=False)

    def run(until, approval=None):
        previous, cursor = worker.admission(out, parent, plan, until, approval)
        charge = store.Charge(out, c.WORLD)
        return worker.execute(
            RECIPE, plan, parent, root, out, until, approval, None, CPU, charge, previous, cursor
        )

    with pytest.raises(ValueError, match="unapproved"):
        run(c.PROFILE + 1)
    with pytest.raises(ValueError, match="unapproved"):
        run(c.LAST + 1, "a" * 64)
    assert run(c.FIRST) == "requested stop reached"
    first = read(out / "latest.json")
    assert first["step"] == c.FIRST
    # Noncommitted work remains private and is removed from the recovered timeline.
    store.append(out / "training.jsonl", dict(step=c.REPLAY, fake=True))
    assert run(c.REPLAY) == "requested stop reached"
    assert len(list(out.glob("replayed-*.jsonl"))) == 1
    state = read(out / "step-008836.json")
    assert state["hours"] > 9 and state["source"] == plan["base_sha256"]
    assert state["release_sha256"] == "b" * 64 and state["long_execution"] == plan
    assert state["tokens"] == c.TOKENS[c.REPLAY] and state["recipe"] == RECIPE.fixed()
    assert state["replays"]["1"]["checks"][0]["gradient_values"] > 0
    replay = deepcopy(state["replays"]["1"])
    assert replay["checks"][0]["tolerance_used"] == 0
    replay["checks"][0]["tolerance_used"] = 5
    with pytest.raises(ValueError, match="gradient or memory"):
        ev.verify_replay(replay, read(out / "execution-65536.json"), state["config"], 1, plan)
    assert run(c.PROFILE) == "awaiting review of 65K qualification"
    audit = out / "qualification-65536.json"
    assert read(audit)["step"] == c.PROFILE and read(audit)["promotion_131072"] is False
    approval = sha(audit)
    with pytest.raises(ValueError, match="receipt"):
        run(c.PROFILE + 1, "0" * 64)
    assert run(c.PROFILE + 1, approval) == "requested stop reached"
    assert read(out / "step-008955.json")["qualification_sha256"] == approval
    assert not any(out.glob("*131072*"))
    # Abbreviate the synthetic ledger between the reviewed checkpoint and final update.
    state = read(out / "step-008955.json")
    state.pop("sha256")
    previous = c.LAST - 1
    logs = out / "training.jsonl"
    with logs.open("a") as fp:
        for step in range(c.PROFILE + 2, c.LAST):
            value = dict(
                stage=1,
                step=step,
                tokens=c.TOKENS[step],
                hours=state["hours"] + (step - c.PROFILE) * 0.01,
                **update_metrics(step),
            )
            fp.write(json.dumps(value) + "\n")
    state.update(
        step=previous,
        tokens=c.TOKENS[previous],
        hours=value["hours"],
        data={
            bundle_path(root, i).name: manifest[bundle_path(root, i).name]
            for i, *_ in bundles()
            if i <= previous
        },
    )
    model, opt = fixture_snapshot(previous)
    store.publish(out / f"step-{previous:06d}.pt", model, opt, state)
    store.append(
        out / "cost.jsonl", dict(step=previous, event="checkpoint", hours=value["hours"])
    )
    assert run(c.LAST, approval) == "awaiting separate 131K review"
    gate = read(out / f"dev-{c.LAST}.json")
    assert gate["gate_65536"] and gate["requires_131072"] and not gate["promotion"]
    assert not any(out.glob("*131072*"))
    assert {f.name: sha(f) for f in parent.iterdir()} == before
    # A changed execution counter cannot be excused by a matching external approval.
    with (out / "execution-65536.json").open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="counter"):
        ev.verify_approval(out, RECIPE, plan, approval)


def test_profile_comparison_binds_parent_release_and_measurement():
    first = {"parent_sha256": "a" * 64, "execution": {"mode": "whole"}}
    second = dict(first, execution={"mode": "stream"})
    profile = dict(
        width=65536,
        stage=1,
        first=c.FIRST + 20,
        last=c.PROFILE,
        warmup=20,
        measured=100,
        mean_board_fraction=0.75,
        mean_gpu_busy=0.93,
        peak_board_fraction=0.90,
        training_throughput=100,
    )
    other = dict(
        profile, training_throughput=95, mean_board_fraction=0.91, peak_board_fraction=0.94
    )
    a = first, "d" * 64, profile
    b = second, "d" * 64, other
    assert ev.compare_profiles([a, b])["preferred_plan_sha256"] == c.digest(second)
    for wrong in (
        a,
        (second, "c" * 64, other),
        (dict(second, parent_sha256="b" * 64), "d" * 64, other),
        (second, "d" * 64, dict(other, width=16384)),
    ):
        with pytest.raises(ValueError):
            ev.compare_profiles([a, wrong])


def test_canonical_source_and_plan_pin(tmp_path):
    plan = {"policy": {"mode": "stream"}, "source": c.source()}
    path = tmp_path / "plan.json"
    path.write_bytes(c.canonical(plan))
    assert c.checked_plan(path, c.digest(plan)) == plan
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        c.checked_plan(path, c.digest(plan))
    with pytest.raises(ValueError):
        c.checked_plan(path, sha(path))

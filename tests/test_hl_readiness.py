"""Read-only launch, confirmation and curriculum checks. Never run an optimizer."""

import argparse
import json
import sqlite3
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from laland import hl_release, hl_report
from laland.hl_checkpoint import exclusive, publish, publish_pair
from laland.hl_config import digest, ownership, recipe
from laland.hl_context import check_store, coverage, requests, stage_limits
from laland.hl_data import (
    DOMAINS,
    MIX,
    boundaries,
    describe,
    fixture,
    pack,
    replay,
    validation_windows,
)
from laland.hl_model import Pair
from laland.hl_objective import Objective, group_parameters, rates
from laland.hl_panel import item_digest
from laland.hl_recovery import check_rank, check_rng, check_shards, consumed, local_shapes
from laland.hl_train import check_destination, launch_state, options, prepare, validate


def test_check_command_rejects_dirty_destination(tmp_path, monkeypatch):
    run = dict(branch=0, origin=0, horizon=3815, config=recipe("pilot"))
    store = SimpleNamespace(
        windows=lambda split: 1000000,
        report={"splits": {"train": {"batches": 7812, "tail": {}}}},
        exposure=lambda start, stop: dict(sources={s: dict(targets=stop - start) for s in MIX}),
    )
    monkeypatch.setattr(hl_release, "prepare", lambda *args: (None, None, store, run))
    monkeypatch.setattr(hl_release, "require", lambda *args: None)
    monkeypatch.setattr(hl_release, "run_steps", lambda *args: pytest.fail("Unexpected training"))
    out = tmp_path / "new"
    args = ["release", "check", "--size", "pilot", "--variant", "low"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="--out"):
        hl_release.main()
    args.extend(["--out", str(out)])
    hl_release.main()
    assert not out.exists()
    out.mkdir()
    publish(out / "run.json", run)
    with pytest.raises(ValueError, match="empty run"):
        hl_release.main()


def recovery_fixture(pair, run, step):
    """Synthetic CPU state with the real ownership order. Never instantiate an optimizer."""
    groups = group_parameters(pair)
    state = {}
    packed = []
    lr_l, lr_h = rates(step, run["horizon"], run["branch"])
    for g in groups:
        ids = []
        low = g["owner"] == "L"
        for p in g["params"]:
            ids.append(len(state))
            state[len(state)] = dict(
                step=torch.tensor(float(step if low else step - run["branch"])),
                exp_avg=torch.zeros_like(p),
                exp_avg_sq=torch.zeros_like(p),
            )
        packed.append(
            dict(
                g,
                params=ids,
                lr=lr_l if low else lr_h,
                betas=(0.9, 0.999),
                eps=1e-8,
                fused=False,
                amsgrad=False,
                maximize=False,
                capturable=False,
                differentiable=False,
            )
        )
    return dict(
        cursor=(step - run["origin"]) * run["config"]["windows"],
        rank=0,
        scheduler=[step, run["horizon"]],
        tokens=step * 64,
        rng=dict(cpu=torch.get_rng_state(), cuda=None),
        param_shapes=local_shapes(groups),
        optimizer=dict(param_groups=packed, state=state),
    )


def recovery_run(pair, **kw):
    return dict(
        dict(
            branch=0,
            origin=0,
            horizon=10,
            world=1,
            config=pair.config,
            history=pair.history,
            variant=pair.variant,
            target=dict(device="cpu"),
            layout=dict(sharded=False),
        ),
        **kw,
    )


@torch.inference_mode()
def test_resume_destination_and_remaining_steps(tmp_path):
    c = recipe("tiny")
    pair = Pair(c).eval()
    run = recovery_run(pair)
    corpus = SimpleNamespace(
        windows=lambda split: 16, exposure=lambda a, b: dict(positions=(b - a) * 64)
    )
    args = SimpleNamespace(out=tmp_path, resume=None, parent=None, foundation=None, steps=8)
    assert check_destination(args, run, corpus) is None
    with exclusive(tmp_path, "probe"):
        with pytest.raises(ValueError, match="active"):
            check_destination(args, run, corpus)
        assert check_destination(args, run, corpus, locked=True) is None
    publish(tmp_path / "run.json", run)

    def save(step, **overrides):
        local = recovery_fixture(pair, run, step)
        local.update(overrides)
        return publish_pair(
            tmp_path, run, step, Objective(pair).state_dict(), local, ownership(pair), 1.0
        )

    args.resume = save(1)
    second = save(2)
    with pytest.raises(ValueError, match="latest"):
        check_destination(args, run, corpus)
    args.resume = second
    assert check_destination(args, run, corpus)[0]["step"] == 2
    args.steps = 2
    with pytest.raises(ValueError, match="remaining"):
        check_destination(args, run, corpus)
    args.steps = 9
    with pytest.raises(ValueError, match="inventory"):
        check_destination(args, run, corpus)
    args.steps = 4
    with pytest.raises(ValueError, match="original"):
        check_destination(args, dict(run, variant="slow"), corpus)
    args.out = tmp_path / "other"
    with pytest.raises(ValueError, match="original"):
        check_destination(args, run, corpus)
    args.out = tmp_path
    args.resume = save(3, cursor=0)
    with pytest.raises(ValueError, match="Sampler"):
        check_destination(args, run, corpus)
    args.steps = 8
    for step, (overrides, message) in enumerate(
        [
            (dict(tokens=10**12), "Token count"),
            (dict(rng=dict(cpu=torch.tensor([1]))), "RNG"),
            (dict(optimizer=dict(param_groups=[], state={})), "AdamW"),
            (dict(rank=1), "rank"),
        ],
        4,
    ):
        args.resume = save(step, **overrides)
        with pytest.raises(ValueError, match=message):
            check_destination(args, run, corpus)


@pytest.mark.parametrize("variant", ["low", "slow", "iterative", "diffusion"])
def test_resume_moments_and_rng(variant):
    pair = Pair(recipe("tiny"), variant).eval()
    run = recovery_run(pair, branch=0 if variant == "low" else 2)
    prior = dict(run=run, step=4)
    saved = recovery_fixture(pair, run, 4)
    before = torch.get_rng_state()
    assert check_rank(saved, prior, 256)
    assert torch.equal(before, torch.get_rng_state())
    for cuda, rng in [
        (True, saved["rng"]),
        (False, dict(cpu=before[:1])),
        (False, dict(cpu=torch.zeros_like(before))),
    ]:
        with pytest.raises(ValueError, match="RNG"):
            check_rng(rng, cuda)
    opt = saved["optimizer"]
    groups = opt["param_groups"]
    g = groups[0]
    state = opt["state"]
    m = state[0]
    for obj, key, value in [
        (g, "owner", "X"),
        (g, "params", list(reversed(g["params"]))),
        (g, "weight_decay", 0.8),
        (g, "eps", float("nan")),
        (opt, "state", {}),
        (state, 0, {}),
        (m, "step", torch.tensor(3.0)),
        (m, "exp_avg", torch.zeros(1)),
        (m, "exp_avg", torch.full_like(m["exp_avg"], float("inf"))),
        (m, "exp_avg_sq", -torch.ones_like(m["exp_avg_sq"])),
    ]:
        old = obj[key]
        obj[key] = value
        with pytest.raises(ValueError, match="AdamW"):
            check_rank(saved, prior, 256)
        obj[key] = old


def test_cumulative_positions_and_shards(monkeypatch):
    run = dict(origin=7, extension=dict(ancestors=[dict(positions=111), dict(positions=100)]))
    store = SimpleNamespace(exposure=lambda start, stop: dict(positions=stop * 16))
    assert consumed(run, store, 7, True) == 211
    assert consumed(run, store, 9, False) == 243
    parts = [[i, 8 - i] for i in range(8)]
    monkeypatch.setattr("laland.hl_recovery.gather", lambda _: parts + deepcopy(parts))
    check_shards([[0], [8]], [28, 36])
    with pytest.raises(ValueError, match="coverage"):
        check_shards([[0], [8]], [28, 35])
    monkeypatch.setattr("laland.hl_recovery.gather", lambda _: parts + parts[::-1])
    with pytest.raises(ValueError, match="coverage"):
        check_shards([[0], [8]], [28, 36])


@torch.inference_mode()
def test_fork_uses_foundation_groups_and_exact_exposure(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    store = tmp_path / "data"
    pack(fixture(tmp_path / "raw"), store, 32)
    args = options(argparse.ArgumentParser()).parse_args(
        [
            "--size",
            "tiny",
            "--variant",
            "low",
            "--steps",
            "4",
            "--data",
            str(store),
            "--out",
            str(root),
        ]
    )
    c, _, source, run = prepare(args, "train")
    pair = Pair(c, "low").eval()
    saved = recovery_fixture(pair, run, 2)
    saved["tokens"] = source.exposure(0, 2)["positions"]
    args.foundation = publish_pair(
        root, run, 2, Objective(pair).state_dict(), saved, ownership(pair), 1.0
    )
    args.variant = "iterative"
    args.out = tmp_path / "child"
    _, _, corpus, child = prepare(args, "train")
    prior, rank_state = launch_state(args, child, corpus)
    assert prior["step"] == child["branch"] == 2
    assert all(g["owner"] == "L" for g in rank_state["optimizer"]["param_groups"])
    assert not args.out.exists()


def test_fixed_validation_finds_late_domains_and_skips_masked():
    sources = ["en_cc"] * 32 + ["zh_cc", "math_l4_nemotron", "qa_llama_nemotron_messages", "zh_cc"]

    class Store:
        def windows(self, split):
            return len(sources)

        def window(self, i, split):
            return [
                dict(
                    document=str(i),
                    ids=np.asarray([0, 1]),
                    offset=0,
                    source=sources[i],
                    active=np.asarray([False, i != 32]),
                )
            ]

    store = Store()
    windows = validation_windows(store, "dev", 32)
    assert len(windows) == 32 and windows[-3:] == [33, 34, 35]
    assert windows == validation_windows(store, "dev", 32)
    objective = Objective(Pair(recipe("tiny"), "low")).eval()
    assert set(validate(objective, store, torch.device("cpu"), dict(seed=42))) == set(DOMAINS)
    sources.pop()
    with pytest.raises(ValueError, match="four domains"):
        validation_windows(store, "dev", 32)


def comparison(seed, model):
    return dict(
        model=model,
        history=model != "low",
        velocity=False,
        config=recipe("pilot"),
        suite="confirmation",
        split="confirmation",
        step=3815,
        horizon=3815,
        branch=954,
        source="same-source",
        phase="train",
        precision="bf16",
        foundation=digest(seed),
        size="pilot",
        tokenizer="pinned",
        data="one",
        draws=1,
        checkpoint=digest([model, seed]),
        seed=seed,
        fixture=False,
        items=[
            dict(
                id=d,
                domain=d,
                mask=digest([False, True]),
                tokens=1,
                nll=1.2 if model == "low" else 1.0,
            )
            for d in DOMAINS
        ],
    )


def test_three_seed_confirmation(tmp_path, monkeypatch):
    pairs = [(comparison(s, "iterative"), comparison(s, "low")) for s in (42, 43, 44)]

    def run(data):
        files = []
        for i, pair in enumerate(data):
            row = []
            for j, result in enumerate(pair):
                name = f"{i}-{j}.json"
                publish(tmp_path / name, result)
                row.append(name)
            files.append(row)
        publish(tmp_path / "index.json", dict(pairs=files))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "report",
                "--runs",
                str(tmp_path / "index.json"),
                "--out",
                str(tmp_path / "results.json"),
            ],
        )
        hl_report.main()
        return json.loads((tmp_path / "results.json").read_text())

    assert run(pairs)["confirmation_quality"] is True
    mixed = deepcopy(pairs)
    mixed[1][0]["model"] = "diffusion"
    with pytest.raises(ValueError, match="Confirmation arm"):
        run(mixed)
    for field, value in [
        ("history", True),
        ("config", recipe("pilot", rounds=4)),
        ("velocity", True),
        ("step", 1200),
        ("fixture", True),
        ("checkpoint", pairs[0][0]["checkpoint"]),
        ("draws", 2),
        ("data", "other"),
        ("phase", "probe"),
        ("foundation", "other"),
    ]:
        bad = deepcopy(pairs)
        bad[-1][1][field] = value
        with pytest.raises(ValueError):
            hl_report.hierarchical(bad, draws=20)
    bad = deepcopy(pairs)
    bad[1][0]["items"][0]["mask"] = "changed"
    with pytest.raises(ValueError, match="masks"):
        hl_report.hierarchical(bad, draws=20)


def test_serving_cost_requires_matched_low_and_provenance():
    hardware = dict(
        gpus=1, model="synthetic", precision="bf16", context=4096, cuda="test", torch="test"
    )

    def arm(batch, model):
        return dict(
            comparison(42, model),
            batch=batch,
            size="full",
            hardware=hardware,
            config=dict(recipe("full"), text_vocab=248066),
        )

    def panel(batch, ref=False):
        model = "Qwen/Qwen3.5-35B-A3B-Base" if ref else "iterative"
        return dict(
            arm(batch, model),
            suite="panel",
            track="base",
            panel="fixed",
            items=[
                dict(
                    domain=d,
                    id=d + str(i),
                    correct=not ref or i == 0,
                    seconds=1,
                    gpu_seconds=1 / batch,
                )
                for d in ("english", "chinese", "math", "code")
                for i in range(8)
            ],
        )

    def timing(batch, model):
        return dict(
            arm(batch, model),
            suite="cost",
            repeats=3,
            requests=100,
            output_tokens=256,
            samples=[
                dict(repeat=r, length=n, seconds=1)
                for r in range(3)
                for n in (512, 2048, 4096)
                for _ in range((99 // batch) + 1)
            ],
        )

    candidate, reference, clock, low = [
        {b: fn(b) for b in (1, 8)}
        for fn in (
            panel,
            lambda b: panel(b, True),
            lambda b: timing(b, "iterative"),
            lambda b: timing(b, "low"),
        )
    ]
    pin = dict(model=reference[1]["model"], revision="a" * 40, checkpoint=digest("base weights"))
    lock = dict(
        contract=digest("panel"),
        track="base",
        references={"base": pin},
        count=32,
        items=item_digest(candidate[1]["items"]),
    )

    def bind(report, track="base", post=None):
        run = {
            k: report[k]
            for k in (
                "config",
                "history",
                "velocity",
                "phase",
                "seed",
                "foundation",
                "branch",
                "horizon",
                "data",
                "tokenizer",
            )
        }
        run.update(track=track, variant=report["model"], post_training=post)
        meta = dict(run=run, step=report["step"], source=report["source"])
        report.update(track=track, checkpoint_meta=meta, checkpoint=digest(meta))

    for b in (1, 8):
        for arm_reports in (candidate, clock, low):
            bind(arm_reports[b])
        reference[b].update(pin)
        for r in (candidate[b], reference[b]):
            r.update(panel=digest(lock), lock=deepcopy(lock))
    assert hl_report.promote(candidate, reference, clock, low)["passed"]
    smaller, small_ref = deepcopy((candidate, reference))
    for r in (smaller, small_ref):
        r[8]["items"] = [i for i in r[8]["items"] if int(i["id"][-1]) < 4]
    with pytest.raises(ValueError, match="locked panel items"):
        hl_report.promote(smaller, small_ref, clock, low)
    smaller[8]["items"] = deepcopy(candidate[8]["items"])
    smaller[8]["items"][0]["id"] = "replacement"
    with pytest.raises(ValueError, match="locked panel items"):
        hl_report.promote(smaller, reference, clock, low)
    altered = deepcopy(reference)
    altered[1]["revision"] = "0" * 40
    with pytest.raises(ValueError, match="pinned Qwen"):
        hl_report.promote(candidate, altered, clock, low)
    post = deepcopy((candidate, reference, clock, low))
    pin = dict(model="Qwen/Qwen3.5-35B-A3B", revision="b" * 40, checkpoint=digest("post weights"))
    for b in (1, 8):
        for arm_reports in post:
            arm_reports[b]["track"] = "post"
        post[1][b].update(pin)
        for r in (post[0][b], post[1][b]):
            r["lock"].update(track="post", references={"post": pin})
            r["panel"] = digest(r["lock"])
    with pytest.raises(ValueError, match="track"):
        hl_report.promote(*post)
    for i in (0, 2, 3):
        for b in (1, 8):
            r = post[i][b]
            bind(
                r,
                "post",
                dict(
                    base_checkpoint=r["checkpoint"],
                    protocol=digest("sft"),
                    data=digest("supervised"),
                    tokens=1000,
                ),
            )
    assert hl_report.promote(*post)["passed"]
    post[0][8]["checkpoint_meta"]["run"]["track"] = "base"
    with pytest.raises(ValueError, match="checkpoint identity"):
        hl_report.promote(*post)
    for key, value in (
        ("seed", 43),
        ("step", 100),
        ("source", "changed"),
        ("foundation", "other"),
        ("tokenizer", "changed"),
        ("history", True),
        ("phase", "profile"),
    ):
        with pytest.raises(ValueError, match="serving"):
            hl_report.serving_control(candidate[1], clock[1], dict(low[1], **{key: value}))
    for b in (1, 8):
        low[b]["config"]["low"][1] = 48
    with pytest.raises(ValueError, match="matching L architecture"):
        hl_report.promote(candidate, reference, clock, low)


def store_at(cap, tasks):
    db = sqlite3.connect(":memory:")
    db.executescript(
        "CREATE TABLE docs(doc INTEGER PRIMARY KEY,task TEXT); CREATE TABLE pieces(doc INTEGER,n INTEGER,split TEXT,win INTEGER,mask TEXT);"
    )
    db.executemany("INSERT INTO docs VALUES (?,?)", enumerate(tasks))
    db.execute("INSERT INTO pieces SELECT doc,?,'train',doc,'[]' FROM docs", (cap,))
    return SimpleNamespace(
        width=cap,
        db=db,
        windows=lambda split: len(tasks),
        exposure=lambda start, stop: dict(sources={s: dict(targets=stop - start) for s in MIX}),
        report={"fixture": False},
        digest="synthetic",
        manifest={"tokenizer": "same"},
    )


def test_linked_budget_independent_of_labels():
    cap = 65536
    sparse = store_at(cap, list(requests(cap, 5 * cap)) + ["plain"] * 15995)
    with pytest.raises(ValueError, match="Missing scheduled"):
        check_store(sparse, 16000 * cap)
    with pytest.raises(ValueError, match="Missing scheduled"):
        check_store(sparse, 16000 * cap, 1600 * cap)
    budget = 200 * cap
    tasks = list(requests(cap, budget))
    mixed = store_at(cap, ["plain"] * 8 + tasks)
    assert sum(check_store(mixed, 208 * cap, budget)["requested"].values()) == budget
    mixed.db.execute("UPDATE pieces SET mask='[[1,65536]]' WHERE win=8")
    with pytest.raises(ValueError, match="no active targets"):
        check_store(mixed, 208 * cap, budget)
    mixed.db.execute("UPDATE pieces SET mask='[]' WHERE win=8")
    with pytest.raises(ValueError, match="Extra linked"):
        check_store(mixed, 208 * cap, budget - cap)
    with pytest.raises(ValueError, match="Misaligned linked"):
        check_store(mixed, 208 * cap, budget - 1)
    updates = [i for i, task in enumerate(tasks) if task == "update"]
    assert len(updates) == 30
    for i in updates[:3]:
        tasks[i] = "span"

    def replay():
        return coverage(((cap, t) for t in tasks), cap, budget)

    assert replay()["shortfalls"] == {"update": 3 * cap}
    tasks[updates[3]] = "span"
    with pytest.raises(ValueError, match="90%"):
        replay()


def test_late_masked_global_batch_and_linked_record():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE docs(doc,src,length,masks,task,split,reason,rank)")
    db.executemany(
        "INSERT INTO docs VALUES (?, 'en_cc', ?, ?, ?, 'train','',0)",
        [(1, 120 * 524288, "[]", "plain"), (2, 524288, "[[0,524288]]", "plain")],
    )
    with pytest.raises(ValueError, match="global batch 121"):
        replay(db, 4096, False)
    db.execute("UPDATE docs SET masks='[[0,524287]]' WHERE doc=2")
    assert replay(db, 4096, False)["train"]["batches"] == 121
    db.execute("DELETE FROM docs WHERE doc=1")
    db.execute("UPDATE docs SET length=16384, task='span', masks='[[1,16384]]'")
    with pytest.raises(ValueError, match="no active targets"):
        replay(db, 16384, False)


def test_holdout_contract_requires_explicit_completion(tmp_path):
    path = tmp_path / "holdouts.json"

    def check(**changes):
        contract = dict(complete=True, revision="rev", intervals=[])
        path.write_text(json.dumps(contract | changes))
        return boundaries(tmp_path, dict(holdouts=describe(path)), {})

    assert not check()
    for value in (False, "false", "true", 1, [], None):
        with pytest.raises(ValueError, match="holdout provenance"):
            check(complete=value)
    for kwargs in (
        dict(revision=" "),
        dict(intervals={}),
        dict(unresolved_shards="shard"),
        dict(unresolved_shards=["unknown"]),
    ):
        with pytest.raises(ValueError):
            check(**kwargs)


@pytest.mark.parametrize("passed", [True, False])
def test_extension_proves_nominal_and_fallback_budgets(tmp_path, monkeypatch, passed):
    from laland import hl_context

    cap = 1048576
    positions = 120 * 16 * cap
    linked = 16 * cap
    stores = {}
    for size in (65536, 131072, cap):
        tasks = list(requests(size, linked)) + ["plain"] * ((positions - linked) // size)
        stores[size] = store_at(size, tasks)
    chosen = cap if passed else 131072
    run = dict(
        phase="train",
        seed=42,
        world=16,
        history=True,
        foundation="same",
        horizon=5000,
        tokenizer="same",
        variant="iterative",
        velocity=False,
        target="same",
        config=dict(context=chosen, windows=16, stride=8, topk=4, text_vocab=248066),
    )
    prior = dict(
        run,
        config=dict(context=524288, windows=16, stride=8, topk=4, text_vocab=248066),
        extension=dict(reference="4k", limit=300),
    )
    parent = dict(step=300, run=prior)
    args = SimpleNamespace(parent="parent", extension=tmp_path / "plan.json")
    publish(
        args.extension,
        dict(
            cap=cap,
            positions=positions,
            linked_positions=linked,
            gate="gate.json",
            stores={str(k): str(k) for k in stores},
        ),
    )
    publish(
        tmp_path / "gate.json",
        dict(
            suite="gate",
            length=524288,
            fixture=False,
            reference="4k",
            checkpoint=digest(parent),
            retrieval=[],
            domains={},
            baseline={},
            capacity=passed,
        ),
    )
    monkeypatch.setattr(hl_context, "verify", lambda *a, **kw: parent)
    monkeypatch.setattr(hl_context, "ancestors", lambda *args: ([], []))
    checked = []
    monkeypatch.setattr(hl_context, "disjoint", lambda store, *args: checked.append(store.width))
    monkeypatch.setattr(hl_context, "Corpus", lambda p: stores[int(p.name)])
    monkeypatch.setattr("laland.hl_evaluate.promotion", lambda *args: passed)

    def proof():
        return hl_context.extension(args, stores[chosen], run)

    nominal = json.loads(args.extension.read_text())
    for n in (32, 119 * 16):
        publish(args.extension, dict(nominal, positions=n * cap))
        with pytest.raises(ValueError, match="120 updates"):
            proof()
    publish(args.extension, nominal)
    ext = proof()
    assert set(checked) == set(stores)
    assert ext["limit"] == 300 + positions // (16 * chosen)
    assert set(ext["proofs"]) == {str(k) for k in stores}
    assert all(sum(r["requested"].values()) == linked for r in ext["proofs"].values())
    # A lost record at 64K invalidates both the nominal plan and the 128K fallback.
    stores[65536].db.execute("UPDATE docs SET task='plain' WHERE doc=?", (linked // 65536 - 1,))
    with pytest.raises(ValueError, match="Missing scheduled"):
        proof()
    parent["step"] -= 1
    with pytest.raises(ValueError, match="prior extension"):
        proof()


def test_profile_and_horizon_at_each_cap():
    positions = 120 * 16 * 1048576
    assert stage_limits(1048576, positions, 300, 2220) == {65536: 2220, 131072: 1260, 1048576: 420}
    with pytest.raises(ValueError, match="65536.*horizon"):
        stage_limits(1048576, positions, 300, 2219)
    with pytest.raises(ValueError, match="120 updates"):
        stage_limits(16384, 119 * 524288, 300, 5000)
    assert stage_limits(16384, 120 * 524288, 300, 420) == {16384: 420}
    with pytest.raises(ValueError, match="Misaligned"):
        stage_limits(16384, 120 * 524288 + 1, 300, 5000)


@pytest.mark.parametrize("phase,steps", [("probe", 2), ("profile", 120)])
def test_experiment_checks_final_stop_before_first_update(tmp_path, monkeypatch, phase, steps):
    args = SimpleNamespace(
        size="pilot",
        fixture=False,
        resume=None,
        out=tmp_path / "unused",
        parent=None,
        foundation=None,
        probe=None,
        steps=1,
    )
    run = dict(config=recipe("pilot"), phase=phase, branch=0, origin=0, horizon=steps)
    store = SimpleNamespace(windows=lambda _: (steps - 1) * 128)
    monkeypatch.setattr(hl_release, "prepare", lambda *_: (None, None, store, run))
    monkeypatch.setattr(hl_release, "verify_proof", lambda *_: None)
    with pytest.raises(ValueError, match="inventory"):
        hl_release.check_experiment(args, phase)
    store.windows = lambda _: steps * 128
    assert hl_release.check_experiment(args, phase) == (run, 0, steps)
    assert not args.out.exists()

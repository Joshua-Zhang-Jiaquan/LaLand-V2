"""Read-only launch, confirmation and curriculum checks. Never run an optimizer."""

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
from laland.hl_context import check_store, coverage, requests
from laland.hl_data import DOMAINS, validation_windows
from laland.hl_model import Pair
from laland.hl_objective import Objective
from laland.hl_train import check_destination, validate


def test_check_command_rejects_dirty_destination(tmp_path, monkeypatch):
    run = dict(branch=0, origin=0, horizon=3815, config=recipe("pilot"))
    store = SimpleNamespace(windows=lambda split: 1000000)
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


@torch.inference_mode()
def test_resume_destination_and_remaining_steps(tmp_path):
    c = recipe("tiny")
    pair = Pair(c).eval()
    run = dict(branch=0, origin=0, horizon=10, world=1, config=c, history=True, variant="iterative")
    corpus = SimpleNamespace(windows=lambda split: 16)
    args = SimpleNamespace(out=tmp_path, resume=None, parent=None, foundation=None, steps=8)
    assert check_destination(args, run, corpus) is None
    with exclusive(tmp_path, "probe"):
        with pytest.raises(ValueError, match="active"):
            check_destination(args, run, corpus)
        assert check_destination(args, run, corpus, locked=True) is None
    publish(tmp_path / "run.json", run)

    def save(step, **overrides):
        local = dict(
            cursor=step * c["windows"],
            scheduler=[step, 10],
            tokens=step * 64,
            rng=dict(cpu=torch.get_rng_state()),
            optimizer=dict(param_groups=[], state={}),
        )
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


def store_at(cap, tasks):
    db = sqlite3.connect(":memory:")
    db.executescript(
        "CREATE TABLE docs(doc INTEGER PRIMARY KEY,task TEXT); CREATE TABLE pieces(doc INTEGER,n INTEGER,split TEXT,win INTEGER);"
    )
    db.executemany("INSERT INTO docs VALUES (?,?)", enumerate(tasks))
    db.execute("INSERT INTO pieces SELECT doc,?,'train',doc FROM docs", (cap,))
    return SimpleNamespace(
        width=cap,
        db=db,
        windows=lambda split: len(tasks),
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


@pytest.mark.parametrize("passed", [True, False])
def test_extension_proves_nominal_and_fallback_budgets(tmp_path, monkeypatch, passed):
    from laland import hl_context

    cap = 1048576
    positions = 32 * cap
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
        config=dict(context=chosen, windows=16),
    )
    prior = dict(
        run, config=dict(context=524288, windows=16), extension=dict(reference="4k", limit=300)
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
    monkeypatch.setattr(hl_context, "Corpus", lambda p: stores[int(p.name)])
    monkeypatch.setattr("laland.hl_evaluate.promotion", lambda *args: passed)

    def proof():
        return hl_context.extension(args, stores[chosen], run)

    ext = proof()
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

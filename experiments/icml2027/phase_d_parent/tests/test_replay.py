"""Verify the immutable native worker protocol with miniature AdamW snapshots."""

from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from data import read, save, sha, bundle_path, bundles
from evaluation.long_context import digest
from long_training import contract as c, evidence as ev
from long_training.tests import test_resume as tiny
from training import audit, config, execution, qualification, store, train
from phase_d_parent import roster, replay
from phase_d_parent.tests.fakes import packet, pins
from phase_d_parent.tests.test_roster import fresh


def setup(monkeypatch, tmp_path):
    doc = packet(monkeypatch)
    lock = roster.proposed(doc, **pins(doc))
    raw_build = config.Recipe.build
    templates = {}
    for spec in lock["approved"][:1] + lock["approved"][3:4]:
        recipe = config.Recipe(**spec["config"])
        with torch.device("meta"):
            templates[recipe.model] = raw_build(recipe).cfg

    def build(recipe):
        m = tiny.Mini()
        m.cfg = templates[recipe.model]
        return m

    monkeypatch.setattr(config.Recipe, "build", build)
    build_opt = train.optimizer
    monkeypatch.setattr(train, "optimizer", lambda m, fused: build_opt(m, False))
    roots = {k: tmp_path / k for k in ("parent16", "parent65", "staged")}

    def write(name, step, hours, *, crossing=None, release=None, held=False):
        stage = config.STEPS[step - 1][0]
        key = ("parent16", "parent65", "staged")[min(stage, 2)]
        out = roots[key] / name
        out.mkdir(exist_ok=True, parents=True)
        recipe = config.Recipe(**roster.spec_for(lock, name)["config"])
        m = build(recipe)
        p = lock["models"][lock["owners"][name]["role"]]
        state = dict(
            recipe=recipe.fixed(),
            config=asdict(m.cfg),
            world=8,
            seed=recipe.seed,
            source=p["source"],
            release_sha256=release or lock["release_sha256"],
            inventory=config.INVENTORY,
            long_dev=config.LONG_DEV,
            screen=reports["screen"],
            annotations=None,
        )
        launch = dict(
            state,
            requested=c.BASE,
            params=p["parameters"],
            teacher_params=1 if recipe.teacher_sha256 else 0,
        )
        if key != "staged":
            save(out / "run.json", launch)
        cost = {"1.0": 100} if step >= 100 else {}
        if crossing:
            cost["100.0"] = crossing
        state.update(
            step=step,
            tokens=c.TOKENS[step],
            hours=hours,
            best={},
            data={
                bundle_path(out, start).name: reports[bundle_path(out, start).name]
                for start, *_ in bundles()
                if start <= step
            },
            pins=sorted(set(recipe.pin_steps + list(cost.values()))),
            cost_steps=cost,
            replays=(
                {"0": read(out / "replay-16384.json")}
                if (out / "replay-16384.json").is_file()
                else {}
            ),
        )
        if held:
            state["blocked"] = step
        if stage:
            state["long_execution"] = dict(parent_sha256=digest("base"))
        if stage >= 2:
            state.update(
                preflight_sha256=digest("preflight"),
                stage_plans={str(i): digest(["plan", i]) for i in range(2, stage + 1)},
            )
        opt = train.optimizer(m, False)
        for group in opt.param_groups:
            group["lr"] = recipe.lr(step, c.TOKENS[step])
        m(torch.ones(2, 3)).mean().backward()
        opt.step()
        for param in opt.state.values():
            param["step"].fill_(step)
        path = out / f"step-{step:06d}.pt"
        store.publish(path, m, opt, state)
        return sha(path)

    reports = doc["releases"]
    return SimpleNamespace(doc=doc, lock=lock, roots=roots, write=write, releases=reports)


def test_crossing_parity_and_shared_release(monkeypatch, tmp_path):
    z = setup(monkeypatch, tmp_path)
    lock = z.lock
    selected = z.doc["intent"]["runs"]["42"]
    arms = {}
    paths = []
    for role, clock in zip(roster.ROLES, (100.1, 100.3), strict=True):
        name = selected[role]
        point = z.write(name, 512, clock, crossing=512)
        end = z.write(name, 2048, 114.0, crossing=512)
        paths.append(z.roots["parent16"] / name)
        arms[role] = dict(
            step=2048,
            sha256=end,
            crossing_sha256=point,
            release=dict(parent16=lock["release_sha256"]),
        )
    witness = dict(lock=digest(lock), seed=42, arms=arms)

    def check(w):
        return replay.crossing(lock, z.releases, w, expected=digest(w), roots=z.roots)

    actual = check(witness)
    assert actual == audit.match(paths, 100.0, 0.02)
    assert [p["hours"] for p in actual["checkpoints"]] == [100.1, 100.3]
    assert sum(lock["teacher_preparation"].values()) == 1.25
    bad = deepcopy(witness)
    bad["arms"]["candidate"]["crossing_sha256"] = digest("wrong")
    with pytest.raises(ValueError):
        check(bad)
    # The same owner can be 65K even if the final receipt is in a later directory.
    for role in roster.ROLES:
        name = selected[role]
        arm = arms[role]
        arm["release"].update(parent65=digest("65K"), staged=digest("later"))
        arm["step"] = 11778
        arm["crossing_sha256"] = z.write(name, 9600, 103.0, crossing=9600, release=digest("65K"))
        arm["sha256"] = z.write(name, 11778, 220.0, crossing=9600, release=digest("later"))
    measured = check(witness)
    assert measured["within_tolerance"] is False
    assert all(r["stage"] == 1 for r in measured["checkpoints"])
    for role in roster.ROLES:
        name = selected[role]
        arms[role]["crossing_sha256"] = z.write(
            name, 11500, 101.0, crossing=11500, release=digest("later")
        )
        arms[role]["sha256"] = z.write(
            name, 11778, 240.0, crossing=11500, release=digest("later")
        )
    assert check(witness)["within_tolerance"]
    # Correctly hashed, internally consistent checkpoints still cannot cross releases.
    name = selected["control"]
    arms["control"]["release"]["staged"] = digest("other")
    arms["control"]["crossing_sha256"] = z.write(
        name, 11500, 101.0, crossing=11500, release=digest("other")
    )
    arms["control"]["sha256"] = z.write(
        name, 11778, 240.0, crossing=11500, release=digest("other")
    )
    with pytest.raises(ValueError, match="different stage"):
        check(witness)


def test_clean_pause_and_exact_parent_boundary(monkeypatch, tmp_path):
    z = setup(monkeypatch, tmp_path)
    lock = z.lock
    w = fresh(lock)
    spec = w["spec"]
    name = spec["id"]
    out = z.roots["parent16"] / name
    recipe = config.Recipe(**spec["config"])
    w["checkpoint"] = z.write(name, 1, 0.01)
    w["confirmation_attempts"] = [
        dict(
            id=name,
            index=1,
            spec=spec,
            commit=lock["commit"],
            release=lock["release_sha256"],
            status="job_succeeded",
        )
    ]
    w["account"]["states"][name + "/001"] = dict(status="job_succeeded")

    def metrics(i):
        row = tiny.update_metrics(i)
        row.update(
            step=i,
            stage=0,
            hours=i * 0.01,
            tokens=c.TOKENS[i],
            packed=recipe.policy if i < c.BASE else None,
        )
        return row

    store.append(out / "training.jsonl", metrics(1))
    for k, event in enumerate(("update", "checkpoint", "restored", "exit")):
        store.append(out / "cost.jsonl", dict(event=event, hours=0.01 + k * 0.001, step=1))
    store.mark(out, "paused at checkpoint")

    def admit(w):
        return replay.admission(
            lock, z.releases, w, expected=digest(w), results=z.roots["parent16"]
        )

    assert admit(w)["attempt"] == 2
    bad = deepcopy(w)
    bad["confirmation_attempts"][0]["commit"] = digest("other")
    with pytest.raises(ValueError):
        admit(bad)
    store.mark(out, "starting")
    with pytest.raises(ValueError, match="pause"):
        admit(w)
    report = tiny.make_dev(16384)
    save(out / "dev-128.json", report)
    save(out / "dev-8834.json", dict(report, promotion=True, hours=c.BASE * 0.01))
    import json

    with (out / "training.jsonl").open("a") as fp:
        for i in range(2, c.BASE + 1):
            row = metrics(i)
            if i == c.BASE:
                row.update(dev=report["causal"])
            fp.write(json.dumps(row) + "\n")
    with (out / "cost.jsonl").open("a") as fp:
        for step in range(2, c.BASE + 1):
            events = ["update"]
            if step in (2, 100, 128, 512, c.BASE):
                events.append("checkpoint")
            if step == 2:
                events.append("restored")
            for j, event in enumerate(events):
                fp.write(
                    json.dumps(dict(step=step, event=event, hours=step * 0.01 + 0.001 * j)) + "\n"
                )
    store.append(out / "cost.jsonl", dict(step=c.BASE, event="exit", hours=89.1))
    ops = dict(forward={"aten.mm.float32": dict(matrix_flops=72, calls=1)})
    mass = dict(coordinates=16, flagged=0, nonpositive=0, nonfinite=0, eps_multiple=16)
    work = execution.combine([dict(ops=ops, mass_audit=mass)] * 8, 2, metrics(2), metrics(2))
    log = out / "execution-16384.json"
    save(log, work)
    sample = dict(values=8, max_abs=0.0, loss_differences=dict.fromkeys(ev.ERRORS, 0.0))
    save(out / "replay-16384.json", dict(step=2, checks=[sample] * 8, execution_sha256=sha(log)))
    execution.finalize(out, qualification.profile(out, 0), sha(log))
    for i in (100, 128, 512):
        z.write(name, i, i * 0.01)
    pin = z.write(name, c.BASE, c.BASE * 0.01)
    w["checkpoint"] = pin
    store.mark(out, "complete")
    result = replay.parent(lock, z.releases, name, out, pin)
    assert result["eligible_65k"] and result["positions"] == 4631290880
    with pytest.raises(ValueError, match="completed"):
        admit(w)
    (out / "step-000100.pt").unlink()
    with pytest.raises(FileNotFoundError):
        replay.parent(lock, z.releases, name, out, pin)
    later = z.write(name, c.BASE + 1, 89.2, release=digest("later"))
    with pytest.raises(ValueError, match="cursor"):
        replay.parent(lock, z.releases, name, out, later)

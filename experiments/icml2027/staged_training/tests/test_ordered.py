"""CPU ledger simulation. The only trained network is an invented three-by-three affine map."""

from types import SimpleNamespace

import pytest
import torch
from data import read, sha
from confirmation.tests.test_stages import report
from long_dev131.tests import synthetic
from long_training import contract as c
from long_training.tests import test_resume as tiny
from training import config, execution, store, train

from staged_training import contract as ct, evidence as ev, worker


def test_schedule():
    assert c.is_hash(ct.schedule_guard())
    for n, lo, profile, hi in [
        (131072, 10883, 11002, 11394),
        (262144, 11395, 11514, 11650),
        (524288, 11651, 11770, 11778),
    ]:
        stage = ct.Stage(n)
        assert stage.pins == (lo, lo + 1, profile, hi)
        assert stage.stream(tiny.RECIPE) == dict(mode="stream", segment=4096, group=16)
        assert c.TOKENS[hi] - c.TOKENS[lo - 1] == 2**30
        stage.require_stop(profile, None)
        stage.require_stop(hi, "a" * 64)
        for until, approval in [
            (profile + 1, None),
            (profile, "a" * 64),
            (hi, None),
            (hi + 1, "a" * 64),
        ]:
            with pytest.raises(ValueError):
                stage.require_stop(until, approval)
    with pytest.raises(ValueError):
        ct.Stage(65536)


def test_all_stages(tmp_path, monkeypatch):
    z = synthetic.make(tmp_path, monkeypatch)
    out = tmp_path / "staged"
    out.mkdir()
    paths = ct.Layout(z.parent, z.child, z.out, out)
    before = {
        p: sha(p) for root in (z.parent, z.child, z.out) for p in root.iterdir() if p.is_file()
    }
    parts = {
        f"part-{start:05d}": (count * b, width)
        for n in ct.WIDTHS
        for start, width, b, count in ct.Stage(n).parts()
    }
    monkeypatch.setattr(
        worker, "Bundle", lambda p: SimpleNamespace(x=SimpleNamespace(shape=parts[p.name]))
    )
    monkeypatch.setattr(worker, "DDP", lambda m, **opts: m)
    monkeypatch.setattr(config, "archive_digest", lambda: "c" * 64)
    dev_calls = []

    def dev(model, root, recipe, width, retrieve):
        dev_calls.append(width)
        r = report(width)
        r.pop("promotion")
        r.update(region_metric="shortlist_induced_top4", linked=z.report["linked"])
        return r

    monkeypatch.setattr(train, "evaluate_dev", dev)
    tape = []

    def update(net, opt, bundle, begin, n, b, step, device, recipe, extra, trace):
        assert b == 16 and begin == ((step - ct.Stage(n).first) % (2**27 // (n * b))) * b
        assert all(group["lr"] == recipe.lr(step, c.TOKENS[step]) for group in opt.param_groups)
        opt.zero_grad(set_to_none=True)
        with execution.section(trace, "forward"):
            loss = net(torch.ones(2, 3)).square().mean()
        with execution.section(trace, "backward"):
            loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        tape.append(step)
        if len(tape) == 1:
            (out / "pause").touch()
        return tiny.update_metrics(step)

    monkeypatch.setattr(train, "update", update)

    def launch(plan, until, approval=None):
        charge = store.Charge(out, c.WORLD)
        w = worker.Worker(paths, plan, z.data, None, tiny.CPU, until, approval, charge)
        result = w.execute()
        charge.record(read(out / "latest.json")["step"], "exit")
        return result

    release = "c" * 64
    anchor = z.checkpoint
    clearance = z.stamp
    history = []
    with pytest.raises(ValueError):
        ev.prepare(paths, 131072, anchor, "0" * 64, release)
    with pytest.raises(FileNotFoundError):
        ev.prepare(paths, 262144, anchor, clearance, release)
    assert not list(out.iterdir())
    for width in ct.WIDTHS:
        s = ct.Stage(width)
        plan = ev.prepare(paths, width, anchor, clearance, release)
        assert plan["origin"]["preflight_gpu_hours"] == 0.2
        assert plan["origin"]["inherited_gpu_hours"] == z.plan["previous_hours"]
        if s.index == 2:
            with pytest.raises(ValueError, match="ownership"):
                launch(plan, s.last, "0" * 64)
            assert launch(plan, s.profile) == "paused at checkpoint"
            assert read(out / "latest.json")["step"] == s.first
            (out / "pause").unlink()
            store.append(out / "training.jsonl", dict(fake=True))
            # A scratch write without a committed pointer remains invisible.
            (out / f"step-{s.replay:06d}.partial").write_bytes(b"torn")
            store.append(
                out / "cost.jsonl",
                dict(step=s.replay, event="failed", hours=z.plan["previous_hours"] + 100.0),
            )
        assert launch(plan, s.profile) == "awaiting profile review"
        if s.index == 2:
            assert len(list(out.glob("replayed-*.jsonl"))) == 1
            assert not (out / f"step-{s.replay:06d}.partial").exists()
            assert (
                read(out / f"step-{s.replay:06d}.json")["hours"]
                > z.plan["previous_hours"] + 100.0
            )
        receipt = out / f"qualification-{width}.json"
        approved = sha(receipt)
        assert read(receipt)["profile"]["measured"] == 100
        prior = read(out / "latest.json")
        assert prior["step"] == s.profile
        if s.index == 2:
            with pytest.raises(ValueError, match="unapproved"):
                launch(plan, s.last, "1" * 64)
            assert prior == read(out / "latest.json")
        assert launch(plan, s.last, approved) == (
            "10B complete, awaiting review" if s.index == 4 else "awaiting next stage clearance"
        )
        if s.index == 3:
            assert dev_calls[-2:] == [262144, 131072]
        boundary = out / f"boundary-{width}.json"
        result = read(boundary)
        assert result["passed"] and result["complete"] == (s.index == 4)
        accounting = result["accounting"]
        assert accounting["combined_gpu_hours"] == accounting["trainer_gpu_hours"] + 0.2
        clearance = sha(boundary)
        history.append((plan, approved, clearance))
        anchor = result["checkpoint_sha256"]
        for step in s.pins:
            assert (out / f"step-{step:06d}.pt").exists()
    assert tape == [
        step
        for step in range(c.LAST + 1, 11779)
        for _ in range(2 if step in [10884, 11396, 11652] else 1)
    ]
    assert read(out / "step-011778.json")["tokens"] == 10**10
    for plan, approved, digest in history:
        chain = ev.rebuild(paths, plan)
        result = chain.boundary(ct.Stage(plan["width"]), approved)
        assert c.digest(result) == digest
    assert all(sha(p) == old for p, old in before.items())
    # Check a modified line with identical JSON semantics against the frozen byte prefix.
    clock = out / "cost.jsonl"
    clock.write_bytes(b" " + clock.read_bytes())
    with pytest.raises(ValueError, match="changed or unapproved"):
        ev.verify_profile(out, tiny.RECIPE, history[0][0], history[0][1])
    with pytest.raises(ValueError, match="cursor behind"):
        ev.charged(out, history[0][0]["origin"], c.LAST)
    with pytest.raises(ValueError, match="immutable"):
        ct.publish_once(out / "boundary-131072.json", {})
    with pytest.raises(ValueError, match="lost pins"):
        state = read(out / "step-011778.json")
        state["pins"].remove(10884)
        ct.validate_state(
            state, {}, 11778, state["data"], state["stage_plans"], state["stage_approvals"]
        )

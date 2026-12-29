import fcntl
import math
import pytest
from evaluation.long_context import digest
from ops import controller as ops
from phase_c_intake import operator
from phase_c_intake.__main__ import main
from .fakes import SINGLE, LOOP, setup, preview, save, close, history


def tree(path):
    return {str(p.relative_to(path)): ops.digest(p) for p in path.rglob("*") if p.is_file()}


def finish(z, pauses):
    key = preview(z)
    out = operator.execute(**z.kw, operation=key, dispatch=True)
    assert out["dispatched"] and out["receipt"]["run"] == SINGLE
    work = z.ledger / out["operation"]["attempt"]
    assert ops.read(work / "manifest.json")["phase_c"]["operation"] == key
    close(work, out["receipt"]["job"])
    history(z, z.arm, pauses)


def test_dry_replay_and_one_shot_dispatch(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    previous = tree(tmp_path)
    interim = operator.execute(**z.kw, name=SINGLE)
    assert tree(tmp_path) == previous and not interim["reviewed"]
    key = preview(z)
    previous = tree(tmp_path)
    out = operator.execute(**z.kw, operation=key)
    assert out["operation_sha256"] == key and not out["dispatched"]
    assert tree(tmp_path) == previous
    assert out["operation"]["reserve_gpu_hours"] == 28 and out["reviewed"]
    assert z.verified == [(SINGLE, 512)] * 3
    assert "CreateJob" not in z.calls
    with pytest.raises(ValueError):
        operator.execute(**z.kw, name=SINGLE, dispatch=True)
    with (z.private / "dispatch.lock").open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            operator.execute(**z.kw, operation=key, dispatch=True)
    real = operator.execute(**z.kw, operation=key, dispatch=True)
    assert real["operation"] == out["operation"] and real["dispatched"]
    with pytest.raises(ValueError):
        operator.execute(**z.kw, operation=key, dispatch=True)
    assert z.calls.count("CreateJob") == 1


def test_clean_pause_and_terminal_cost_keep_the_original_publication(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    save(z.run / "pins.json", [129, 173])
    target = z.proposal["clock"]["target_hours"]
    step = math.ceil(target * 100)
    assert step % 128 and step / 100 <= target * 1.02
    finish(z, (step,))
    assert set(ops.read(z.run / "pins.json")) == {129, 173, *range(512, 2049, 128)}
    note = operator.execute(**z.kw, name=SINGLE)["operation"]
    assert note["match"]["published"]["step"] == step and note["match"]["eligible"]
    assert note["protect"] == sorted({129, 173, step, *range(512, 2049, 128)})
    assert note["attempt"] == "003"
    finish(z, (step, 2048))
    queries = len(z.calls)
    packet = operator.execute(**z.kw, name=SINGLE, terminal=True)
    assert len(z.calls) == queries and not packet["dispatched"]
    receipt = packet["evidence"]
    assert digest(receipt) == packet["evidence_sha256"]
    assert receipt["checkpoints"] == [f"results/{SINGLE}/step-{i:06d}.pt" for i in (step, 2048)]
    assert receipt["match"]["published"]["step"] == step
    assert set(map(int, receipt["retained"])) == {step, *range(512, 2049, 128)}
    with pytest.raises(ValueError, match="restart boundary"):
        operator.execute(**z.kw, name=SINGLE)
    path = z.ledger / "003" / "manifest.json"
    unwrapped = ops.read(path)
    del unwrapped["phase_c"]
    save(path, unwrapped)
    with pytest.raises(ValueError, match="unreviewed"):
        operator.execute(**z.kw, name=SINGLE, terminal=True)


def test_guard_missing_peer_pending_other_project_and_hour_locks(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    key = preview(z)
    save(z.private / "observed-commitments.json", {"peer": 16})
    z.peers = [
        dict(
            job_id="other",
            project_id="other",
            logic_compute_group_id="other",
            name="laland-v2-existing",
            gpu_count=16,
            status="job_pending",
        )
    ]
    z.jobs["peer"] = dict(
        job_id="peer",
        project_id="elsewhere",
        logic_compute_group_id=ops.GROUP,
        name="existing",
        gpu_count=16,
        status="job_restarting",
    )
    for dispatch in (False, True):
        with pytest.raises(ValueError, match="GPU commitment limit"):
            operator.execute(**z.kw, operation=key, dispatch=dispatch)
    assert ops.read(z.private / "observed-commitments.json") == {"peer": 16, "other": 16}
    z.jobs["peer"].update(status="job_succeeded")
    assert operator.execute(**z.kw, operation=key)["committed_before"] == 16
    monkeypatch.setitem(ops.PHASE_HOURS, "finalist", 27)
    with pytest.raises(ValueError, match="phase budget"):
        operator.execute(**z.kw, operation=key, dispatch=True)
    assert "CreateJob" not in z.calls and not (z.run / "pins.json").exists()
    assert "job_restarting" not in ops.ACTIVE


def test_wrong_nominee_and_stale_approval(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="unregistered shortlist"):
        operator.execute(**z.kw, name="s22-persistent-s42")
    key = preview(z)
    with pytest.raises(ValueError, match="stale"):
        save(z.run / "pins.json", [52])
        operator.execute(**z.kw, operation=key, dispatch=True)
    with pytest.raises(ValueError, match="changed"):
        save(z.locks / (key + ".json"), dict(name=LOOP))
        operator.execute(**z.kw, operation=key, dispatch=True)
    with pytest.raises(ValueError, match="proposal"):
        operator.execute(**dict(z.kw, shortlist=digest("foreign")), name=SINGLE)
    z.proposal["specs"][SINGLE]["config"]["steps"] -= 1
    foreign = digest(z.proposal)
    save(z.locks / (foreign + ".json"), z.proposal)
    with pytest.raises(ValueError, match="recipe"):
        operator.execute(**dict(z.kw, approval=foreign), name=SINGLE)
    assert "CreateJob" not in z.calls


def test_protect_release_digest_and_paused_cursors(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    key = preview(z)
    for path in (z.run / "pause", z.source / "extra.py", z.private / "pause"):
        path.touch()
        with pytest.raises(ValueError):
            operator.execute(**z.kw, operation=key, dispatch=True)
        path.unlink()

    def changed(path, subst):
        raw = path.read_bytes()
        path.write_bytes(subst(raw))
        with pytest.raises(ValueError):
            operator.execute(**z.kw, operation=key, dispatch=True)
        path.write_bytes(raw)

    changed(z.run / "cost.jsonl", lambda raw: b" " + raw)
    changed(z.run / "training.jsonl", lambda raw: b" " + raw)
    changed(z.run / "step-000512.pt", lambda raw: raw + b".")
    changed(z.source / "experiments/icml2027/ops/worker.sh", lambda raw: raw + b"\n")
    changed(z.ledger / "001/request.json", lambda raw: raw.replace(b"bash", b"zsh"))
    changed(
        z.private / "screen/reports" / (SINGLE + ".json"),
        lambda raw: raw.replace(b"200000000", b"199999999"),
    )
    assert "CreateJob" not in z.calls


def test_missed_publication_deleted_pins_and_changed_attempt(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    finish(z, (639,))
    prior = ops.read(z.run / "pins.json")
    save(z.run / "pins.json", prior[:-1])
    with pytest.raises(ValueError, match="lost pin"):
        preview(z)
    save(z.run / "pins.json", prior)
    altered = z.ledger / "001" / "exit"
    old = altered.read_bytes()
    altered.write_text("0 3333")
    with pytest.raises(ValueError, match="unreviewed"):
        preview(z)
    altered.write_bytes(old)
    history(z, z.arm, (654,), scale=10)
    with pytest.raises(ValueError, match="matched budget"):
        preview(z)
    history(z, z.arm, (643,))
    (z.run / "step-000640.pt").unlink()
    with pytest.raises(ValueError, match="missing"):
        preview(z)
    assert z.calls.count("CreateJob") == 1


def test_no_raw_restart_options(monkeypatch):
    monkeypatch.setattr("os.umask", lambda mode: 0)
    base = ["--private", "/tmp", "--pilot", "/tmp"]
    for other in (
        ["--restart", "--submit", "file"],
        ["preview", "--dispatch"],
        ["operation", "--name", SINGLE],
        ["terminal", "--dispatch"],
    ):
        with pytest.raises(SystemExit):
            main(base + other)


def test_guard_refuses_to_price_missing_durations_at_zero(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    z.jobs["reference"].pop("running_time_ms")
    with pytest.raises(ValueError, match="terminal charge"):
        preview(z)
    assert "CreateJob" not in z.calls


def test_cpu_restart_verifies_every_optimizer_counter(tmp_path, monkeypatch):
    from dataclasses import asdict
    import torch
    from long_training.tests.test_resume import Mini
    from training import config, store, train
    from phase_c_intake.evidence import verify_optimizer
    from campaign import matrix
    from analysis_dev import screens
    from nomination import register

    label = "17-lexical"
    arm = matrix.experiment(label, matrix.catalog(register.ANCHOR)[label], screens.SUBJECT)
    original = config.Recipe(**arm["config"])
    recipe = config.Recipe(**matrix.extend(arm)["config"])
    assert original.fixed() == recipe.fixed()
    monkeypatch.setattr(config.Recipe, "build", lambda cfg: Mini())
    model = recipe.build()
    opt = train.optimizer(model, True)
    for step in (512, 957, 2048):
        tokens = step * 524288
        for group in opt.param_groups:
            group["lr"] = recipe.lr(step, tokens)
            assert group["lr"] == original.lr(step, tokens)
            for p in group["params"]:
                opt.state[p] = dict(
                    step=torch.tensor(float(step)),
                    exp_avg=p.detach().clone(),
                    exp_avg_sq=p.detach().square(),
                )
        meta = dict(step=step, config=asdict(model.cfg), tokens=tokens, recipe=recipe.fixed())
        path = tmp_path / f"step-{step:06d}.pt"
        store.publish(path, model, opt, meta)
        verify_optimizer(tmp_path, recipe, step)
        opt.state[model.weight]["step"].sub_(1)
        store.publish(path, model, opt, meta)
        with pytest.raises(ValueError, match="partial optimizer"):
            verify_optimizer(tmp_path, recipe, step)


def test_all_clean_screen_attempts_are_priced_and_pinned(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch, screen_pauses=(256,))
    first = operator.execute(**z.kw, name=SINGLE)
    assert first["operation"]["attempt"] == "003"
    finish(z, (633,))
    resumed = operator.execute(**z.kw, name=SINGLE)
    assert resumed["operation"]["attempt"] == "004"
    old = z.ledger / "001" / "closed.json"
    save(old, dict(ops.read(old), running_time_ms=5))
    with pytest.raises(ValueError, match="screen ledger"):
        preview(z)


def test_latent_origin_and_teacher_preparation_once(tmp_path, monkeypatch):
    from analysis_dev import screens
    from campaign import matrix

    z = setup(tmp_path, monkeypatch, latent=True)
    name = "s23-latent-s42"
    first = operator.execute(**z.kw, name=name)
    key = first["operation_sha256"]
    assert first["operation"]["commit"] == screens.LATENT_ORIGIN
    save(z.locks / (key + ".json"), first["operation"])
    out = operator.execute(**z.kw, operation=key, dispatch=True)
    work = z.private / "ledger" / name / "002"
    assert ops.read(work / "manifest.json")["inputs"] == {matrix.TEACHER: matrix.TEACHER_DIGEST}
    close(work, out["receipt"]["job"])
    step = math.ceil((z.proposal["clock"]["target_hours"] - 1.25) * 100)
    history(z, z.specs[name], (step,))
    publication = operator.execute(**z.kw, name=name)["operation"]["match"]["published"]
    assert publication["total_hours"] == publication["trainer_hours"] + 1.25
    (z.private / matrix.TEACHER).write_bytes(b"other teacher")
    with pytest.raises(ValueError, match="checkpoint digest"):
        operator.execute(**z.kw, name=name)


def test_off_grid_provenance():
    from types import SimpleNamespace
    from phase_c_intake.evidence import published_at

    recipe = SimpleNamespace(pin_steps=[642], pin_hours=[1.0])
    trace = {"hours": [0.75] * 640 + [1.1, 1.2, 1.3], "exits": {"643": 1.4}}
    for step in (640, 642, 643):
        published_at(step, {}, trace, recipe)
    meta = dict(hours=1.1, pins=[641], cost_steps={"1.0": 641})
    published_at(641, meta, trace, recipe)
    for altered in [
        dict(meta, cost_steps={"1.0": 640}),
        dict(meta, pins=[]),
        dict(meta, hours=0.9),
    ]:
        with pytest.raises(ValueError, match="off-grid"):
            published_at(641, altered, trace, recipe)


def test_every_intermediate_checkpoint_must_pass_replay(tmp_path, monkeypatch):
    from phase_c_intake import evidence

    z = setup(tmp_path, monkeypatch)
    finish(z, (768,))
    verified = evidence.verify_optimizer

    def wrong(folder, recipe, step):
        verified(folder, recipe, step)
        if step == 640:
            raise ValueError("embedded metadata mismatch")

    monkeypatch.setattr(evidence, "verify_optimizer", wrong)
    with pytest.raises(ValueError, match="embedded metadata"):
        preview(z)
    assert z.verified[-1] == (SINGLE, 640)
    assert z.calls.count("CreateJob") == 1


def test_rewritten_earlier_payload_with_updated_sidecar(tmp_path, monkeypatch):
    import torch
    from phase_c_intake import evidence

    path = tmp_path / "step-000640.pt"
    torch.save({"meta": dict(step=768, tokens=768 * 524288)}, path)
    save(path.with_suffix(".json"), dict(step=640, tokens=640 * 524288, sha256=ops.digest(path)))
    with pytest.raises(ValueError, match="sidecar mismatch"):
        evidence.checked_payload(tmp_path, 640, None)

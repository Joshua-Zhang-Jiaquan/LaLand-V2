from pathlib import Path
import pytest
from ops import controller as c, worker as w


def spec():
    return dict(
        id="diag-a128", kind="diagnose", phase="diagnose", minutes=45, checkpoint="A/step-000128.pt"
    )


def test_limits():
    s = spec()
    a = dict(committed=24, charged_and_reserved={"diagnose": 494}, states={})
    c.eligible(a, s)
    for patch in (
        dict(committed=25),
        dict(states={"diag-a128/001": {"status": "job_pending"}}),
        dict(charged_and_reserved={"diagnose": 495}),
    ):
        with pytest.raises(ValueError):
            c.eligible(dict(a, **patch), s)
    for patch in (
        dict(minutes=-1),
        dict(phase="evaluate"),
        dict(id="../../out"),
        dict(checkpoint="../step-000128.pt"),
    ):
        with pytest.raises(ValueError):
            c.validate_spec(dict(s, **patch))


def test_counting():
    j = dict(project_id=c.PROJECT, status="job_queuing", name="any", logic_compute_group_id=c.GROUP)
    assert c.committed(j)
    assert c.committed(dict(j, project_id="other", name="laland-v2-existing"))
    assert c.committed(dict(j, project_id="other", status="job_running"))
    assert not c.committed(dict(j, status="job_succeeded"))


def test_identity(tmp_path, monkeypatch):
    work = tmp_path / "ledger/diag-a128/001"
    repo = tmp_path / "release/abc"
    monkeypatch.setattr(w, "REPO", repo)
    pilot = tmp_path / "pilot"
    ck = tmp_path / "pins/A/step-000128.pt"
    for d in (work, repo, pilot, tmp_path / "hl-next16", ck.parent):
        d.mkdir(parents=True)
    ck.touch()
    (tmp_path / "hl-next16/hold").touch()
    files = repo / "files.sha256"
    files.write_text("digest")
    s = spec()
    c.save(work / "spec.json", s)
    m = dict(
        name="diag-a128/001",
        phase="diagnose",
        commit="abc",
        release=c.digest(files),
        spec=c.digest(work / "spec.json"),
    )
    c.save(work / "manifest.json", m)
    args = (work, tmp_path, pilot, c.digest(work / "manifest.json"))
    cmd, minutes = w.launch_arguments(*args)
    assert minutes == 45 and "--nproc-per-node=8" in cmd and str(ck) in cmd
    with pytest.raises(FileExistsError):
        c.save(work / "manifest.json", m, True)
    c.save(work / "spec.json", dict(s, minutes=2880))
    with pytest.raises(ValueError):
        w.launch_arguments(*args)


def test_ambiguous(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "list_mine", lambda *_: {})
    with pytest.raises(ValueError, match="ambiguous"):
        c.recover_receipt(tmp_path, {"name": "queued"})


def test_published_objective_design():
    from training.config import Recipe

    paths = sorted((c.REPO / "experiments/icml2027/configs").glob("obj-*.json"))
    seen = set()
    for path in paths:
        spec = c.read(path)
        assert c.validate_spec(spec) == path.stem
        r = Recipe(**spec["config"])
        assert r.policy == [12, 1536, 64] and r.seed == 42 and r.steps == 512
        assert r.router_weight == 0.05 and r.pin_hours == [1.0]
        seen.add((r.answer_norm, r.router_norm, r.answer_weight))
    assert len(paths) == len(seen) == 6
    assert seen == {(a, r, 0.01) for a in (False, True) for r in (False, True)} | {
        (True, True, 0.05),
        (True, True, 0.10),
    }


def test_score_registration():
    for path in (c.REPO / "experiments/icml2027/configs").glob("score-*.json"):
        spec = c.read(path)
        assert c.validate_spec(spec) == path.stem
        for patch in (
            dict(checkpoints=[]),
            dict(head_off=1),
            dict(checkpoints=spec["checkpoints"] * 2),
            dict(checkpoints=["results/only/../../bad.pt"]),
            dict(checkpoints=["tests/B/step-000128.pt"]),
            dict(oracle="0"),
            dict(language=1),
        ):
            with pytest.raises(ValueError):
                c.validate_spec(dict(spec, **patch))


def test_no_teaching_from_confirmation(tmp_path):
    recipe = dict(
        id="test-latent",
        steps=512,
        model="research",
        architecture=dict(refinement="diffusion"),
        teacher_sha256="a" * 64,
    )
    s = dict(kind="train", id=recipe["id"], config=recipe, phase="screen", minutes=120)
    with pytest.raises(ValueError, match="teacher"):
        c.validate_spec(s)
    teacher = "results/teacher-42/step-000128.pt"
    data = tmp_path / teacher
    data.parent.mkdir(parents=True)
    data.touch()
    c.save(data.with_suffix(".json"), dict(step=128, recipe={"id": "teacher-42"}))
    manifest = tmp_path / "ledger/teacher-42/001/spec.json"
    manifest.parent.mkdir(parents=True)
    c.save(manifest, dict(phase="confirmation"))
    assert c.train_module(s) == "training.train"
    s = dict(s, teacher=teacher)
    assert c.train_module(s) == "ops.latent_train"
    assert c.validate_spec(s) == s["id"]
    with pytest.raises(ValueError, match="development only"):
        c.check_inputs(tmp_path, tmp_path / "pilot", s)


@pytest.mark.parametrize(
    "phase,n", [("screen", 38), ("finalist", 4), ("confirmation", 6), ("transfer", 2)]
)
def test_scientific_inventory_includes_prior_attempts(tmp_path, phase, n):
    for i in range(n):
        folder = tmp_path / "ledger" / f"s{i}" / "001"
        folder.mkdir(parents=True)
        c.save(folder / "spec.json", dict(phase=phase, id=f"s{i}"))
    cfg = dict(seed=45 if phase == "transfer" else 42)
    c.phase_inventory(tmp_path, dict(phase=phase, id="s0", config=cfg))
    with pytest.raises(ValueError, match="limit"):
        c.phase_inventory(tmp_path, dict(phase=phase, id="s100", config=cfg))


def test_position_audit_binds_known_inputs_and_explicit_interventions(tmp_path, monkeypatch):
    spec = c.read(c.REPO / "experiments/icml2027/configs/score-routes.json")
    identity = c.validate_spec(spec)
    for change in (
        dict(oracle=False),
        dict(language=False),
        dict(head_off=False),
        dict(position="1"),
        dict(checkpoints=["pins/B/step-000128.pt"]),
    ):
        with pytest.raises(ValueError):
            c.validate_spec(dict(spec, **change))
    args = _score_args(tmp_path, monkeypatch, spec, identity)
    assert {"evaluation.lexical", "--position", "--head-off", "--oracle", "--language"} <= set(args)


def test_frozen_reader_uses_only_live_proposals(tmp_path, monkeypatch):
    spec = c.read(c.REPO / "experiments/icml2027/configs/score-content.json")
    identity = c.validate_spec(spec)
    for change in (
        dict(content=False),
        dict(id="other"),
        dict(content=1),
        dict(position=True),
        dict(oracle=True),
        dict(language=True),
        dict(head_off=True),
        dict(checkpoints=spec["checkpoints"][::-1]),
        dict(checkpoints=["pins/B/step-008834.pt"]),
    ):
        with pytest.raises(ValueError):
            c.validate_spec(dict(spec, **change))
    args = _score_args(tmp_path, monkeypatch, spec, identity)
    assert {"content_reader.development", "--checkpoint", "--data", "--out"} <= set(args)
    assert not {"--position", "--head-off", "--oracle", "--language"} & set(args)
    assert args[args.index("--checkpoint") + 1 : args.index("--data")] == [
        str(tmp_path / k) for k in spec["checkpoints"]
    ]


def _score_args(tmp_path, monkeypatch, spec, identity):
    work = tmp_path / "ledger" / identity / "001"
    pilot = tmp_path / "pilot"
    repo = tmp_path / "release/test"
    for target in (work, pilot, repo, tmp_path / "hl-next16"):
        target.mkdir(parents=True)
    (tmp_path / "hl-next16/hold").touch()
    (repo / "files.sha256").write_text("source")
    monkeypatch.setattr(w, "REPO", repo)
    c.save(work / "spec.json", spec)
    inputs = {}
    for name in spec["checkpoints"]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
        inputs[name] = c.digest(path)
        c.save(path.with_suffix(".json"), dict(sha256=inputs[name]))
    extra = {}
    if identity == "score-seed":
        report = tmp_path / "screen/reports/s24-latent-persistent-s42.json"
        report.parent.mkdir(parents=True)
        c.save(report, dict(
            step=512, split="development", status="complete", checkpoint=inputs[name],
            receipt=dict(id=path.parent.name),
        ))
        c.save(path.parent / "dev-512.json", dict(split="development"))
        extra["seed_inputs"] = c.seed_inputs(tmp_path, inputs)
    c.save(
        work / "manifest.json",
        dict(
            spec=c.digest(work / "spec.json"),
            phase="evaluate",
            name=f"{identity}/001",
            **extra,
            release=c.digest(repo / "files.sha256"),
            inputs=inputs,
            commit="test",
        ),
    )
    args, _ = w.launch_arguments(work, tmp_path, pilot, c.digest(work / "manifest.json"))
    return args


def test_finalist_measurement_protects_plan(tmp_path, monkeypatch):
    name = "score-finalists"
    lock = tmp_path / "locks" / name / "plan.json"
    lock.parent.mkdir(parents=True)
    lock.write_text("immutable lock")
    bound = c.digest(lock)
    steps = ["results/s21-local-s42/step-001802.pt", "results/s21-local-s42/step-002048.pt"]
    request = dict(
        id=name,
        phase="evaluate",
        kind="score",
        minutes=90,
        checkpoints=steps,
        language=False,
        oracle=False,
        finalist_plan=bound,
    )
    assert c.validate_spec(request) == name
    c.validate_spec(dict(request, checkpoints=steps[1:]))
    for change in (
        dict(oracle=True),
        dict(content=True),
        dict(language=True),
        dict(position=True),
        dict(head_off=True),
        dict(finalist_plan="bad"),
        dict(checkpoints=steps[::-1]),
        dict(checkpoints=steps[:1]),
        dict(checkpoints=["pins/B/step-008834.pt"]),
        dict(checkpoints=["results/s21-local-s42/step-000512.pt", steps[1]]),
        dict(checkpoints=["results/s21-local-s43/step-002048.pt"]),
    ):
        with pytest.raises(ValueError):
            c.validate_spec(dict(request, **change))
    args = _score_args(tmp_path, monkeypatch, request, name)
    assert args[args.index("--module") + 1 : args.index("--checkpoint")] == [
        "finalist_worker",
        "run",
    ]
    assert args[args.index("--expected") + 1] == bound
    assert args[args.index("--plan") + 1] == str(lock)
    assert not {"--language", "--oracle", "--head-off", "--position"} & set(args)
    lock.write_text("changed")
    with pytest.raises(ValueError, match="changed finalist"):
        c.finalist_plan(tmp_path, request)


@pytest.mark.parametrize("name", sorted(c.REVIEW_MODULES))
def test_preregistered_review_slots(name, tmp_path, monkeypatch):
    s = c.read(c.REPO / ("experiments/icml2027/configs/" + name + ".json"))
    assert c.validate_spec(s) == name
    for fields in (
        dict(observer=None),
        dict(observer="other"),
        dict(id="unknown"),
        dict(language=True),
        dict(position=True),
        dict(oracle=True),
        dict(content=True),
        dict(checkpoints=["pins/B/step-008834.pt"]),
    ):
        with pytest.raises(ValueError):
            c.validate_spec(dict(s, **fields))
    args = _score_args(tmp_path, monkeypatch, s, name)
    assert args[args.index("--module") + 1] == c.REVIEW_MODULES[name][0]
    assert ("--extrapolate" in args) == (name == "score-r8")
    assert not {"--oracle", "--position", "--head-off", "--language"} & set(args)
    if name == "score-protected":
        assert "--sha256" not in args
    else:
        off = args.index("--sha256") + 1
        assert args[off : off + len(s["checkpoints"])] == [
            c.digest(tmp_path / k) for k in s["checkpoints"]
        ]


def test_synthetic_qualification_never_accepts_corpus_or_checkpoint(tmp_path, monkeypatch):
    req = dict(
        kind="qualify", id="qualify-memory-v1", phase="diagnose", minutes=60, source="a" * 64
    )
    name = c.validate_spec(req)
    for patch in (
        dict(id="train"),
        dict(phase="screen"),
        dict(source="z" * 64),
        dict(minutes=180),
        dict(checkpoints=["pins/B/step-008834.pt"]),
        dict(data="document"),
        dict(teacher=None),
    ):
        with pytest.raises(ValueError):
            c.validate_spec(dict(req, **patch))
    work = tmp_path / "ledger" / name / "001"
    pilot = tmp_path / "pilot"
    repo = tmp_path / "release/qtest"
    cli = repo / "experiments/icml2027/long_probe/qualify.py"
    for key in (work, pilot, cli.parent, tmp_path / "hl-next16"):
        key.mkdir(parents=True)
    cli.touch()
    (tmp_path / "hl-next16/hold").touch()
    (repo / "files.sha256").write_text("source")
    monkeypatch.setattr(w, "REPO", repo)
    c.save(work / "spec.json", req)
    c.save(
        work / "manifest.json",
        dict(
            spec=c.digest(work / "spec.json"),
            name=name + "/001",
            phase=req["phase"],
            release=c.digest(repo / "files.sha256"),
            inputs={},
            commit="qtest",
        ),
    )
    args, minutes = w.launch_arguments(work, tmp_path, pilot, c.digest(work / "manifest.json"))
    assert minutes == 60 and args[args.index("--source-sha256") + 1] == req["source"]
    assert {"--no-python", "-B", "-u", "-I", str(cli), "--nproc-per-node=8"} <= set(args)
    assert not {"--data", "--module", "--checkpoint", str(pilot)} & set(args)
    assert c.check_inputs(tmp_path, pilot, req) == {}


def test_seed_receipts_are_fixed_at_admission(tmp_path, monkeypatch):
    spec = c.read(c.REPO / "experiments/icml2027/configs/score-seed.json")
    args = _score_args(tmp_path, monkeypatch, spec, "score-seed")
    report = Path(args[args.index("--report") + 1])
    assert c.digest(report) == args[args.index("--report-sha256") + 1]
    dev = tmp_path / "results/s24-latent-persistent-s42/dev-512.json"
    assert c.digest(dev) == args[args.index("--dev-sha256") + 1]
    c.save(dev, dict(split="development", changed=True))
    work = tmp_path / "ledger/score-seed/001"
    with pytest.raises(ValueError, match="changed S24 review"):
        w.launch_arguments(work, tmp_path, tmp_path / "pilot", c.digest(work / "manifest.json"))
    c.save(dev, dict(split="test"))
    with pytest.raises(ValueError, match="mismatched S24"):
        w.launch_arguments(work, tmp_path, tmp_path / "pilot", c.digest(work / "manifest.json"))

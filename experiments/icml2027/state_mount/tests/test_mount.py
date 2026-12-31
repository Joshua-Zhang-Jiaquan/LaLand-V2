"""All paths and bytes belong to a temporary, generated mock admission."""

import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from campaign import matrix
from evaluation.long_context import digest
from ops import controller as ops
from state_loop import layout, recipe, train, worker
from state_mount import command, operator, shared, verify as v


def store(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return path


@pytest.fixture
def example(tmp_path, monkeypatch):
    private = tmp_path / "control"
    private.mkdir(mode=0o700)
    pilot = tmp_path / "student's space" / "pilot"
    pilot.mkdir(parents=True)
    store(pilot.parent / "hl-next16/hold", b"held")
    wheel = store(pilot.parent / "runtime/wheels" / ops.TOKENIZERS, b"generated")
    monkeypatch.setattr(ops, "TOKENIZER_WHEEL", v.sha(wheel))

    teacher = store(private / matrix.TEACHER, b"synthetic only")
    receipt = teacher.with_suffix(".json")
    ops.save(
        receipt,
        dict(step=128, world=8, seed=42, sha256=v.sha(teacher), recipe={"id": teacher.parent.name}),
    )
    teacher_attempt = private / "ledger" / teacher.parent.name / "001"
    teacher_attempt.mkdir(parents=True)
    ops.save(teacher_attempt / "spec.json", {"phase": "screen"})
    monkeypatch.setattr(matrix, "TEACHER_DIGEST", v.sha(teacher))
    monkeypatch.setattr(v, "SIDECAR", v.sha(receipt))

    commit = "4" * 64
    release = private / "release" / commit
    source = Path(__file__).resolve().parents[2]
    index = []
    for child in v.ENTRY:
        path = store(release / v.ICML / child, (source / child).read_bytes())
        index.append(f"{v.sha(path)}  {v.ICML / child}\n")
    store(release / "files.sha256", "".join(index).encode())
    root = shared(pilot)
    configs = [recipe.design(arm, 120) for arm in recipe.ROSTER]
    records = {c["id"]: digest(c) for c in configs}
    review = dict(
        version=recipe.VERSION,
        source=recipe.identity("research"),
        panel=layout.PANEL,
        seed=42,
        minimum_hours=500,
        target_positions=10**10,
        cases=layout.CASES,
        suffixes=layout.SUFFIXES,
        teacher=v.sha(teacher),
        teacher_sidecar=v.sha(receipt),
        commit=commit,
        release=v.sha(release / "files.sha256"),
        recipes=records,
        minutes=dict.fromkeys(records, 90),
        attempts=dict.fromkeys(records, "001"),
    )
    locks = private / "locks" / recipe.VERSION
    locks.mkdir(parents=True)

    def prepare(
        arm="P2", *, attempt="001", spec_update=None, review_update=None, manifest_update=None
    ):
        spec = recipe.spec_for(recipe.design(arm, 120), 90)
        spec.update(spec_update or {})
        rid = spec["id"]
        ticket = dict(review, **(review_update or {}))
        pin = digest(ticket)
        ops.save(locks / (pin + ".json"), ticket)
        work = private / "ledger" / rid / attempt
        work.mkdir(parents=True)
        ops.save(work / "spec.json", spec)
        ops.save(work / "config.json", spec["config"])
        manifest = dict(
            name=rid + "/" + attempt,
            phase=spec["phase"],
            spec=v.sha(work / "spec.json"),
            inputs={matrix.TEACHER: review["teacher"]},
            commit=commit,
            release=review["release"],
            iterative_review=pin,
            before=0,
            created=1,
        )
        manifest.update(manifest_update or {})
        ops.save(work / "manifest.json", manifest)
        args = [
            "bash",
            str(release / v.ICML / "ops/worker.sh"),
            str(work),
            str(private),
            str(pilot),
            v.sha(work / "manifest.json"),
        ]
        return SimpleNamespace(
            args=args,
            work=work,
            rid=rid,
            remote=root / "ledger" / rid / attempt,
            ticket=root / "locks" / recipe.VERSION / (pin + ".json"),
        )

    return SimpleNamespace(
        private=private,
        pilot=pilot,
        root=root,
        release=release,
        review=review,
        teacher=teacher,
        receipt=receipt,
        prepare=prepare,
        code=root / "release" / commit,
    )


def test_all_workers_exact_input_and_launch(example, monkeypatch):
    x = example
    assert x.root == x.pilot.parent / "icml2027/state-loop"
    monkeypatch.setitem(worker.launch.__globals__, "REPO", x.code)
    staged = x.root / matrix.TEACHER
    first = None
    for arm in recipe.ROSTER:
        item = x.prepare(arm)
        cli = shlex.split(command(item.args))
        assert cli == [
            "bash",
            str(x.code / v.ICML / "state_mount/worker.sh"),
            str(item.remote),
            str(x.root),
            str(x.pilot),
            item.args[-1],
        ]
        argv, minutes = worker.launch(item.remote, x.root, x.pilot, item.args[-1])
        assert argv == [
            "torchrun",
            "--standalone",
            "--nnodes=1",
            "--nproc-per-node=8",
            "--max-restarts=0",
            "--module",
            "state_loop.train",
            "--config",
            str(item.remote / "config.json"),
            "--teacher",
            str(staged),
            "--data",
            str(x.pilot),
            "--out",
            str(x.root / "results" / item.rid),
        ]
        assert minutes == 90
        assert (x.private / "results" / item.rid).readlink() == x.root / "results" / item.rid
        for a, b in [(x.teacher, staged), (x.receipt, staged.with_suffix(".json"))]:
            assert not a.samefile(b) and a.read_bytes() == b.read_bytes()
            assert b.stat().st_mode & 0o777 == 0o600
        assert staged.parent.stat().st_mode & 0o777 == 0o700
        if first is None:
            first = staged.stat().st_ino
        assert first == staged.stat().st_ino
        for name in v.FILES:
            assert (item.remote / name).read_bytes() == (item.work / name).read_bytes()
        assert (
            not (item.work / "request.json").exists() and not (item.remote / "worker.log").exists()
        )
        with pytest.raises(ValueError, match="attempt"):
            command(item.args)


@pytest.mark.parametrize(
    "key",
    [
        "minutes",
        "attempts",
        "commit",
        "release",
        "teacher",
        "teacher_sidecar",
        "recipes",
        "source",
        "panel",
    ],
)
def test_review_binding(example, key):
    x = example
    rid = recipe.design("P2", 120)["id"]
    value = {"minutes": {rid: 91}, "attempts": {rid: "002"}, "recipes": {rid: "b" * 64}}.get(
        key, "b" * 64
    )
    item = x.prepare(review_update={key: value})
    with pytest.raises(ValueError):
        command(item.args)
    assert not x.root.exists()


@pytest.mark.parametrize(
    "where",
    [
        "teacher",
        "receipt",
        "manifest",
        "config",
        "inputs",
        "redirect",
        "script",
        "pause",
        "hold",
        "spec",
        "phase",
        "release",
        "unlisted",
        "recipe",
    ],
)
def test_changed_source(example, where):
    x = example
    item = x.prepare(
        manifest_update={"inputs": {}} if where == "inputs" else None,
        spec_update=(
            {"phase": "reserve"}
            if where == "phase"
            else ({"extra": 1} if where == "recipe" else None)
        ),
    )
    if where in ("teacher", "receipt"):
        getattr(x, where).write_bytes(b"bad")
    elif where in ("manifest", "spec", "config"):
        (item.work / (where + ".json")).write_bytes(b"{}")
    elif where == "redirect":
        saved = x.receipt.with_suffix(".old")
        x.receipt.rename(saved)
        x.receipt.symlink_to(saved)
    elif where == "script":
        item.args[1] = "/invalid/ops/worker.sh"
    elif where == "pause":
        (x.private / "pause").touch()
    elif where == "hold":
        (x.pilot.parent / "hl-next16/hold").unlink()
    elif where == "release":
        (x.release / v.ICML / "state_loop/train.py").write_bytes(b"changed")
    elif where == "unlisted":
        (x.release / "torch.py").touch()
    with pytest.raises(ValueError):
        command(item.args)
    assert not item.remote.exists()


@pytest.mark.parametrize(
    "kind",
    [
        "payload",
        "receipt",
        "symlink",
        "missing",
        "extra",
        "perms",
        "code",
        "ticket",
        "pause",
        "redirect",
        "ledger",
        "later",
        "config",
    ],
)
def test_queued_integrity_and_reuse(example, kind):
    x = example
    first = x.prepare()
    command(first.args)
    payload = x.root / matrix.TEACHER
    if kind == "payload":
        payload.write_bytes(b"changed")
    elif kind == "receipt":
        payload.with_suffix(".json").write_bytes(b"{}")
    elif kind == "symlink":
        payload.unlink()
        payload.symlink_to(x.teacher)
    elif kind == "missing":
        payload.with_suffix(".json").unlink()
    elif kind == "extra":
        (payload.parent / "other.pt").touch()
    elif kind == "perms":
        payload.chmod(0o644)
    elif kind == "code":
        (x.code / v.ICML / "state_loop/train.py").write_bytes(b"bad")
    elif kind == "ticket":
        first.ticket.write_bytes(b"{}")
    elif kind == "pause":
        (x.root / "pause").symlink_to(x.root / "missing")
    elif kind == "redirect":
        old = payload.parent.with_name("renamed")
        payload.parent.rename(old)
        payload.parent.symlink_to(old)
    elif kind == "later":
        (first.remote.parent / "002").mkdir(mode=0o700)
    elif kind == "ledger":
        (first.remote / "exit").write_text("0 100")
    elif kind == "config":
        (first.remote / "config.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        v.mounted(first.remote, x.root, x.pilot, first.args[-1], x.code)
    if kind not in ("ledger", "config", "later"):
        second = x.prepare("D2")
        with pytest.raises(ValueError):
            command(second.args)
        assert not second.remote.exists()


def test_staging_failure_cannot_publish_partial_teacher(example, monkeypatch):
    item = example.prepare()
    copy = operator._copy

    def interrupted(src, dst):
        if src == example.receipt:
            raise OSError("interrupted")
        copy(src, dst)

    monkeypatch.setattr(operator, "_copy", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        command(item.args)
    assert not item.remote.exists()
    assert not list((example.root / "results").iterdir())


def test_reviewed_resume_and_queue_change(example, monkeypatch):
    x = example
    first = x.prepare()
    command(first.args)
    rid = first.rid
    ops.save(first.work / "request.json", {})
    ops.save(first.work / "closed.json", dict(status="job_succeeded"))
    store(first.remote / "exit", b"0 100")
    (first.remote.parent / "worker.lock").touch(mode=0o600)
    out = x.root / "results" / rid
    out.mkdir(mode=0o700)
    store(out / "status", b"complete")
    latest = store(out / "step-000120.pt", b"artificial")
    latest.chmod(0o600)
    cursor = dict(step=120, file=latest.name, sha256=v.sha(latest))
    ops.save(out / "latest.json", cursor)
    cfg = recipe.design("P2", 8834)
    base = dict(
        seed=42,
        world=8,
        source=x.review["source"],
        recipe=recipe.Recipe(**cfg).fixed(),
        release_sha256=x.review["release"],
    )
    ops.save(out / "run.json", base)
    ops.save(latest.with_suffix(".json"), dict(**base, **cursor, tokens=120 * 524288))
    profile = {"width": 16384}
    dev = {"synthetic": True}
    ops.save(out / "dev-120.json", dev)
    # Synthetic equivalents of the previous profile and development measurements.
    monkeypatch.setitem(train._preflight.__globals__, "profile", lambda _: profile)
    monkeypatch.setattr(layout, "cases", lambda _: layout.CASES)
    monkeypatch.setattr(layout, "summary", lambda _: None)
    second = x.prepare(
        attempt="002",
        spec_update={"config": cfg},
        review_update=dict(
            recipes={rid: digest(cfg)},
            attempts={rid: "002"},
            profiles={rid: digest(profile)},
            cursors={rid: digest(cursor)},
            scores={rid: digest(dev)},
        ),
    )
    command(second.args)
    ops.save(out / "latest.json", dict(cursor, sha256="0" * 64))
    with pytest.raises(ValueError, match="stale restart"):
        v.mounted(second.remote, x.root, x.pilot, second.args[-1], x.code)

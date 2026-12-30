"""Exercise the stored command via a fresh isolated interpreter and an inert shell."""

import json
import os
import shlex
import subprocess

import pytest
from campaign import matrix
from data import bundle_path, bundles
from evaluation.long_context import digest
from finalist_dev import reports
from ops import controller as ops
from phase_c_intake import evidence, operator
from training import config
from . import fakes

SHELL = b"""printf '%s\\n' "$0" "$@"\n"""


def queued(tmp_path, mp, *, paused=False, latent=False):
    mp.setattr(reports, "SCREEN_RELEASE", digest("screen"))
    mp.setattr(reports, "LONG_DEV", digest("long-dev"))
    mp.setattr(config, "LONG_DEV", reports.LONG_DEV)
    z = fakes.setup(tmp_path / "path with ' spaces", mp, latent=latent, shell=SHELL)
    name = "s23-latent-s42" if latent else fakes.SINGLE
    z.run = z.private / "results" / name
    z.ledger = z.private / "ledger" / name
    for i, *_ in bundles():
        folder = bundle_path(z.pilot, i)
        folder.mkdir()
        (folder / "release.json").write_text(json.dumps("screen" if i == 1 else i))
    (z.pilot / "long-dev").mkdir()
    (z.pilot / "long-dev/release.json").write_text(json.dumps("long-dev"))

    def submit():
        preview = operator.execute(**z.kw, name=name)
        key = preview["operation_sha256"]
        z.op = z.locks / (key + ".json")
        fakes.save(z.op, preview["operation"])
        ticket = operator.execute(**z.kw, operation=key, dispatch=True)
        z.work = z.ledger / ticket["operation"]["attempt"]
        z.command = ops.read(z.work / "request.json")["command"]
        job = ticket["receipt"]["job"]
        assert z.command == z.jobs[job]["command"]
        return job

    job = submit()
    if paused:
        fakes.close(z.work, job)
        fakes.history(z, z.specs[name], (639,))
        submit()
    z.shell = (
        z.private / "release" / ops.read(z.op)["commit"] / "experiments/icml2027/ops/worker.sh"
    )
    return z


def launch(z, *, reject=False, command=None):
    def tree():
        return {
            p: ops.digest(p)
            for folder in (z.run, z.work)
            for p in folder.iterdir()
            if p.is_file() and not p.is_symlink()
        }

    before = tree()
    result = subprocess.run(
        ["/bin/sh", "-c", command or z.command],
        cwd=z.private,
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert tree() == before
    if reject:
        assert result.returncode != 0 and not result.stdout
        assert (
            "refused" in result.stderr or "manifest" in result.stderr or "prelude" in result.stderr
        )
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [
            str(z.shell),
            str(z.work),
            str(z.private),
            str(z.pilot),
            ops.digest(z.work / "manifest.json"),
        ]
    return result.stderr


@pytest.mark.parametrize("paused,latent", [(False, False), (True, False), (False, True)])
def test_frozen_worker_arguments_and_request_replay(tmp_path, monkeypatch, paused, latent):
    z = queued(tmp_path, monkeypatch, paused=paused, latent=latent)
    argv = shlex.split(z.command)
    assert argv[:5] == ["python", "-I", "-B", "-S", "-c"]
    assert len(argv[5]) < 1024 and argv[-1] == evidence.r.sha(evidence.preflight())
    monkeypatch.setattr(evidence, "PRELUDE", tmp_path / "unavailable")
    replay = evidence.request(
        z.template, z.private, z.pilot, z.work, ops.read(z.work / "spec.json"), ops.read(z.op)
    )
    assert replay == ops.read(z.work / "request.json")
    launch(z)
    if latent:
        (z.private / matrix.TEACHER).write_bytes(b"changed teacher")
        launch(z, reject=True)
    if paused:
        (z.run / "step-000512.pt").unlink()
        launch(z, reject=True)


def test_no_worker_on_post_admission_drift(tmp_path, monkeypatch):
    z = queued(tmp_path, monkeypatch)

    def change(path, data):
        original = path.read_bytes()
        if data is None:
            path.unlink()
        else:
            path.write_bytes(data)
        launch(z, reject=True)
        path.write_bytes(original)

    latest = z.run / "latest.json"
    old = z.run / "step-000128.pt"
    old.write_bytes(b"prior publication")
    meta = fakes.metadata(z.arm, z, 128)
    meta.update(sha256=ops.digest(old))
    fakes.save(old.with_suffix(".json"), meta)
    stale = dict(file=old.name, step=128, sha256=meta["sha256"])
    for cursor in (None, b"{}", json.dumps(stale).encode(), b"null"):
        change(latest, cursor)
    for path in (
        z.run / "step-000512.pt",
        z.run / "step-000512.json",
        z.run / "execution-16384.json",
        z.run / "cost.jsonl",
        z.run / "training.jsonl",
        z.run / "status",
        z.run / "pins.json",
        z.ledger / "001/exit",
        z.work / "config.json",
        z.locks / "active.json",
        z.op,
        z.shell,
        z.pilot / "screen/release.json",
        z.pilot.parent / "runtime/wheels" / ops.TOKENIZERS,
    ):
        change(path, b"[]")
    for marker in (z.private / "pause", z.run / "pause", z.run / "blocked.json", z.work / "exit"):
        marker.touch()
        launch(z, reject=True)
        marker.unlink()
    launch(z)


def test_reject_redirects_and_forged_source_before_execution(tmp_path, monkeypatch):
    z = queued(tmp_path, monkeypatch)
    manifest = z.work / "manifest.json"
    for p in (manifest, z.run / "latest.json", z.run / "step-000512.pt", z.shell, z.op):
        copy = tmp_path / "same-bytes"
        p.rename(copy)
        p.symlink_to(copy)
        launch(z, reject=True)
        p.unlink()
        copy.rename(p)
    (z.run / "pause").symlink_to(tmp_path / "absent")
    launch(z, reject=True)
    (z.run / "pause").unlink()
    launch(z)
    altered = dict(ops.read(manifest), prelude="print('must never execute')")
    fakes.save(manifest, altered)
    assert "changed manifest" in launch(z, reject=True)
    argv = shlex.split(z.command)
    argv[-2] = ops.digest(manifest)
    assert "changed prelude" in launch(z, reject=True, command=shlex.join(argv))


def test_screen_and_score_commands_unchanged(tmp_path, monkeypatch):
    z = queued(tmp_path, monkeypatch)
    work = z.ledger / "001"
    screen = ops.read(work / "manifest.json")
    cmd = shlex.join(
        [
            "bash",
            str(z.shell),
            str(work),
            str(z.private),
            str(z.pilot),
            ops.digest(work / "manifest.json"),
        ]
    )
    assert ops.read(work / "request.json")["command"] == cmd
    score = dict(z.arm, kind="score", phase="evaluate")
    assert evidence.request(z.template, z.private, z.pilot, work, score, screen)["command"] == cmd


def test_preview_checks_execution_record_before_reservation(tmp_path, monkeypatch):
    z = fakes.setup(tmp_path, monkeypatch)
    (z.run / "execution-16384.json").write_bytes(b"altered")
    with pytest.raises(ValueError, match="execution record"):
        fakes.preview(z)
    assert "CreateJob" not in z.calls


def test_recheck_original_evidence_in_queue(tmp_path, monkeypatch):
    z = queued(tmp_path, monkeypatch)
    op = ops.read(z.op)
    path = z.private / next(iter(op["preserved"]))
    saved = path.read_bytes()
    path.write_bytes(saved + b" ")
    assert "prior reporting input" in launch(z, reject=True)
    path.unlink()
    launch(z, reject=True)
    path.write_bytes(saved)
    launch(z)


def test_check_older_matched_payload(tmp_path):
    from phase_c_intake import prelude, queued as worker

    path = tmp_path / "results/example/step-000768.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"model and optimizer")
    dev = tmp_path / "previous"
    dev.write_bytes(b"committed")
    side = dict(sha256=prelude.sha(path))
    fakes.save(path.with_suffix(".json"), side)
    op = dict(
        step=800,
        name="example",
        preserved={"previous": prelude.sha(dev)},
        match=dict(published=dict(step=768)),
        retained={"768": prelude.digest(side)},
    )
    worker.verify_preserved(tmp_path, op, vars(prelude))
    path.write_bytes(b"partial")
    with pytest.raises(SystemExit, match="matched payload"):
        worker.verify_preserved(tmp_path, op, vars(prelude))

"""Tiny retired and live stores with a single shared lock."""

import fcntl
import json
from pathlib import Path

import pytest

from campaign import matrix
from ops import controller as ops
from state_mount import verify as v
from state_mount.archive import RECORDS, import_teacher


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value if type(value) is bytes else json.dumps(value).encode())
    path.chmod(0o600)
    return path


@pytest.fixture
def stores(tmp_path, monkeypatch):
    source, private, pilot = (tmp_path / k for k in ("archive", "active", "pilot"))
    pilot.mkdir()
    put(tmp_path / "hl-next16/hold", b"hold")
    wheel = put(tmp_path / "runtime/wheels" / ops.TOKENIZERS, b"wheel")
    monkeypatch.setattr(ops, "TOKENIZER_WHEEL", v.sha(wheel))
    for control in (source, private):
        control.mkdir(mode=0o700)
        (control / "results").mkdir(mode=0o700)
    put(source / "pause", b"retired")
    (private / "dispatch.lock").symlink_to(put(source / "dispatch.lock", b""))
    payload = put(source / matrix.TEACHER, b"synthetic")
    rid = payload.parent.name
    pin = v.sha(payload)
    side = put(
        payload.with_suffix(".json"),
        dict(step=128, world=8, seed=42, sha256=pin, recipe=dict(id=rid)),
    )
    monkeypatch.setattr(matrix, "TEACHER_DIGEST", pin)
    monkeypatch.setattr(v, "SIDECAR", v.sha(side))
    for control in (source, private):
        folder = control / "ledger" / rid / "001"
        cfg = dict(seed=42)
        put(folder / "config.json", cfg)
        spec = put(
            folder / "spec.json", dict(kind="train", phase="screen", id=rid, config=cfg)
        )
        put(
            folder / "manifest.json",
            dict(spec=v.sha(spec), name=rid + "/001", phase="screen"),
        )
        put(folder / "request.json", dict(task_priority=4))
        put(folder / "receipt.json", dict(job_id="simulated"))
        put(folder / "closed.json", dict(job_id="simulated", status="job_succeeded"))
    put(payload.parent / "step-000512.pt", b"not requested")
    return source, private, pilot


def test_copy_exact_pair_once(stores):
    source, private, _ = stores
    expected = dict(
        teacher=matrix.TEACHER_DIGEST, sidecar=v.SIDECAR, mirrored_records=6
    )
    assert import_teacher(*stores) == expected
    target = private / matrix.TEACHER
    before = target.stat()
    assert import_teacher(*stores) == expected
    assert target.stat().st_ino == before.st_ino
    assert set(target.parent.iterdir()) == {target, target.with_suffix(".json")}
    assert target.read_bytes() == (source / matrix.TEACHER).read_bytes()
    assert (source / "pause").read_bytes() == b"retired"


@pytest.mark.parametrize("field", RECORDS)
def test_one_changed_record(stores, field):
    _, private, _ = stores
    folder = private / "ledger" / Path(matrix.TEACHER).parent.name / "001"
    put(folder / (field + ".json"), {})
    with pytest.raises(ValueError):
        import_teacher(*stores)
    assert not (private / matrix.TEACHER).parent.exists()


@pytest.mark.parametrize(
    "kind",
    ["lock", "active", "retired", "held", "payload", "receipt", "stale", "unlisted"],
)
def test_reject(stores, kind):
    a, b, pilot = stores
    target = b / matrix.TEACHER
    if kind == "lock":
        (b / "dispatch.lock").unlink()
        put(b / "dispatch.lock", b"")
    elif kind == "active":
        put(b / "pause", b"")
    elif kind == "retired":
        (a / "pause").unlink()
    elif kind == "held":
        (pilot.parent / "hl-next16/hold").unlink()
    elif kind == "payload":
        put(a / matrix.TEACHER, b"wrong")
    elif kind == "receipt":
        put((a / matrix.TEACHER).with_suffix(".json"), {})
    elif kind == "stale":
        target.parent.mkdir(mode=0o700)
        put(target, b"wrong")
    else:
        put(b / "ledger" / target.parent.name / "002" / "manifest.json", {})
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        import_teacher(*stores)
    if kind == "stale":
        assert target.read_bytes() == b"wrong"
    else:
        assert not target.parent.exists()


def test_refuse_busy_lock(stores):
    source, private, _ = stores
    with (source / "dispatch.lock").open("r+b") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            import_teacher(*stores)
    assert not (private / matrix.TEACHER).parent.exists()

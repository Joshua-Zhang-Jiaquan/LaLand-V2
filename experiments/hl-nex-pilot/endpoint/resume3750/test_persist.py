import hashlib
import json

import persist as storage
import pytest


@pytest.mark.parametrize("fail", [False, True])
def test_reserved_copy(tmp_path, monkeypatch, fail):
    old, local, dest, reserved = (tmp_path / p for p in ("old", "local", "dest", "reserved"))
    old.mkdir()
    name = "step-00003815"
    endpoint = local / name
    endpoint.mkdir(parents=True)
    (old / "L.pt").write_bytes(b"initial checkpoint")
    (old / "complete.json").write_text(
        json.dumps(dict(digest=storage.PARENT, step=3750, files={"L.pt": "example"}))
    )
    (endpoint / "L.pt").write_bytes(b"new")
    (endpoint / "complete.json").write_text("{}")
    (local / "train.jsonl").write_text("sample\n")
    storage.reserve(old, reserved)
    inode = (reserved / "L.pt").stat().st_ino

    def validate(p, training):
        assert training
        assert hashlib.sha256((p / "L.pt").read_bytes()).digest() == hashlib.sha256(b"new").digest()
        if p == reserved and fail:
            raise ValueError("checksum mismatch")
        return dict(step=3815, run=dict(variant="low"), files={"L.pt": "example"})

    monkeypatch.setattr(storage, "verify", validate)
    if fail:
        with pytest.raises(ValueError, match="checksum"):
            storage.persist(local, reserved, dest)
        assert not (dest / name).exists() and (reserved / "reserved").is_file()
        return
    storage.persist(local, reserved, dest)
    assert (dest / name / "L.pt").stat().st_ino == inode
    assert (dest / "train.jsonl").read_text() == "sample\n"
    assert not reserved.exists()
    assert (old / "L.pt").read_bytes() == b"initial checkpoint"

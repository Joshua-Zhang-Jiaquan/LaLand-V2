"""Synthetic development supplements including digest, truncation and custody failures."""

from hashlib import sha256
import json

import numpy as np
import pytest

from cycle_four import supplement as s


def test_stage_and_replay(tmp_path, monkeypatch):
    root = tmp_path / "pilot"
    folder = tmp_path / "hl-round2" / "panel"
    folder.mkdir(parents=True)
    source = tmp_path / "source"
    doc = np.arange(17152, dtype="<u4").tobytes()
    prefix = doc[: 16896 * 4]
    source.write_bytes(b"head" + doc)
    rows = [
        dict(
            domain=s.DOMAINS[i // 64],
            path=str(source),
            offset=1,
            length=17152 if i else 16896,
            content=sha256(doc if i else prefix).hexdigest(),
        )
        for i in range(256)
    ]

    def write(name, raw):
        (folder / name).write_bytes(raw)
        return sha256(raw).hexdigest()

    panel = write("panel.u32", prefix * 256)
    private = write("private.json", json.dumps(rows).encode())
    release = write(
        "release.json",
        json.dumps(dict(documents=256, sha256=panel, split="dev", private=private)).encode(),
    )
    payload = b"\xff" * 1024 + doc[-1024:] * 255
    expected = sha256(payload).hexdigest()
    monkeypatch.setattr(s, "RELEASE", release)
    monkeypatch.setattr(s, "PANEL", panel)
    monkeypatch.setattr(s, "SUPPLEMENT", expected)
    assert s.stage(root) == expected
    path = tmp_path / "hl-round4" / s.NAME
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700
    assert s.load(root).tobytes() == payload
    before = path.stat()
    assert s.stage(root) == expected and path.stat().st_mtime_ns == before.st_mtime_ns
    source.write_bytes(b"head" + doc[:-1])
    with pytest.raises(ValueError):
        s.derive(root)
    path.write_bytes(payload[:-1])
    with pytest.raises(ValueError):
        s.stage(root)
    assert path.read_bytes() == payload[:-1]
    write("private.json", b"[]")
    with pytest.raises(ValueError):
        s.derive(root)

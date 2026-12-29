from pathlib import Path
import json
import pytest
from shared_dev import protocol as p
from shared_dev import worker


def fixture(route="protected"):
    return dict(kind="generation", route=route)


def test_resume_and_replay(tmp_path):
    folder = tmp_path / "run"
    source = fixture()
    rows = p.payload(folder, source)
    rows.append({"one": True})
    pin = p.persist(folder, source, rows, 1.0)
    assert p.payload(folder, source, resume=pin) == rows
    with pytest.raises(ValueError):
        p.finish(folder, source, pin)
    with pytest.raises(ValueError):
        p.payload(folder, fixture("native"), resume=pin)
    with pytest.raises(ValueError):
        p.payload(folder, source, resume="1" * 64)
    with pytest.raises(FileExistsError):
        p.payload(folder, source)
    rows *= p.COUNTS["generation"]
    pin = p.persist(folder, source, rows, 5.0)
    complete = p.finish(folder, source, pin)
    assert p.open_packet(folder, source, complete) == (rows, 5.0)
    for f in (
        lambda: p.finish(folder, source, pin),
        lambda: p.payload(folder, source, resume=pin),
        lambda: p.open_packet(folder, source, pin),
        lambda: p.open_packet(folder, fixture("native"), complete),
    ):
        with pytest.raises(ValueError):
            f()
    (folder / "progress.json").write_text("[]")
    with pytest.raises(ValueError):
        p.open_packet(folder, source, complete)


def test_symlink_and_ownership(tmp_path):
    dest = tmp_path / "run"
    source = fixture()
    p.payload(dest, source)
    digest = p.persist(dest, source, [{}], 1.0)
    link = tmp_path / "link"
    link.symlink_to(dest)
    with pytest.raises(ValueError):
        p.payload(link, source, resume=digest)
    dest.chmod(0o755)
    with pytest.raises(ValueError):
        p.payload(dest, source, resume=digest)
    with pytest.raises(ValueError):
        p.payload(Path("noncanonical"), source)


@pytest.mark.parametrize("seconds", [float("nan"), float("inf"), 0.0, -1.0, True])
def test_invalid_cost(tmp_path, seconds):
    with pytest.raises(ValueError):
        p.persist(tmp_path, fixture(), [1], seconds)


def test_unregistered_options():
    for k, r in (("other", "native"), ("generation", "arbitrary"), ("text", "oracle")):
        with pytest.raises(ValueError):
            p.identity(k, r)
    with pytest.raises(ValueError):
        next(p.inputs(None, "test"))
    assert p.COUNTS == {"generation": 72, "text": 128}
    assert p.SIZES == (4096, 16384)


def test_source_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    out = tmp_path / "private"
    with pytest.raises(ValueError, match="wrong approved"):
        worker.evaluate(None, out, None, None, "generation", "native", "f" * 64)
    assert not out.exists()


def test_clean_resume_cursor(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(worker, "Frozen", lambda _: None)
    monkeypatch.setattr(worker, "load_cpu", lambda *_: None)
    monkeypatch.setattr(p, "inputs", lambda *_: iter(("linked", i) for i in range(72)))
    monkeypatch.setattr(p, "key", lambda label, idx: idx)
    seen = []

    def score(label, i, *_):
        seen.append(i)
        if i == 17 and seen.count(17) == 1:
            raise InterruptedError
        return i

    monkeypatch.setattr(worker, "score", score)
    src = p.identity("generation", "native")
    folder = tmp_path / "packet"
    args = (None, folder, None, None, "generation", "native", p.digest(src))
    with pytest.raises(InterruptedError):
        worker.evaluate(*args)
    progress = folder / "progress.json"
    assert len(json.loads(progress.read_text())["rows"]) == 17
    worker.evaluate(*args, resume=p.sha(progress))
    assert seen == [*range(18), *range(17, 72)]
    rows, _ = p.open_packet(folder, src, p.sha(folder / "complete.json"))
    assert len(rows) == 72 and all(row["result"] == i for i, row in enumerate(rows))

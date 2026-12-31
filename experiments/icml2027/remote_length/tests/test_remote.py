"""Generated cases. Every neural value is assigned here, no inference is run."""

import hashlib
import json
import numpy as np
import pytest

import remote_length as length
from remote_length import run as project
from remote_endpoint import run as r
from remote_endpoint.tests.test_run import sample


def inputs():
    rng = np.random.default_rng(42)
    x = np.arange(800, dtype="<u4")
    y = np.arange(1900, 2700, dtype="<u4")
    x[100:105] = [3, 4, 5, 6, 7]
    x[-260:-255] = [3, 4, 5, 6, 7]
    y[100:105] = [3, 4, 5, 6, 8]
    b = rng.uniform(1, 12, size=(2, 256))
    return x, y, b


def test_remote_match_and_scores():
    x, y, b = inputs()
    (near, full, dyn, static), t, digest = length.one(x, y, b, 320)
    assert t["all"]["targets"] == 256 and t["first"]["targets"] == 8
    assert t["all"] == t["first"] + t["later"]
    assert t["first"]["correct_remote"] >= 1
    assert t["first"]["changed_by_exchange"] >= 1
    assert len(digest) == 32
    np.testing.assert_allclose(near, b, rtol=0, atol=1e-13)
    np.testing.assert_allclose(dyn[:, :, 0], static[:, :, 0], rtol=0, atol=1e-12)
    assert np.all(dyn[:, 0, 0] < near[:, 0])
    assert np.all(dyn[:, 1, 0] > near[:, 0])
    product = np.log(2) - np.logaddexp(-near[:, None].sum(-1), -full.sum(-1))
    np.testing.assert_allclose(dyn.sum(-1), product, atol=1e-10, rtol=0)


def test_future_ids_and_scores_do_not_change_prior_predictions():
    x, y, b = inputs()
    before = length.one(x, y, b, 320)[0]
    x[-221:] += 5200
    b[:, -221:] += 3
    for v, w in zip(length.one(x, y, b, 320)[0], before, strict=True):
        np.testing.assert_array_equal(v[..., :35], w[..., :35])


def test_buffer_reranked_only():
    x, y, b = inputs()
    x[:] = 7
    metrics, t, _ = length.one(x, y, b, 320)
    assert t["all"]["active"] == 256
    assert t["all"]["changed_by_exchange"] == t["all"]["active_remote"] == 0
    for v in metrics[1:]:
        np.testing.assert_allclose(v[:, 0], metrics[0], atol=1e-12, rtol=0)


def test_wrong_rows(monkeypatch):
    x, y, b = inputs()
    with pytest.raises(ValueError):
        length.one(x, y[:-3], b, 320)
    with pytest.raises(ValueError):
        length.one(x, y, b.astype(np.float32), 320)
    with pytest.raises(ValueError):
        length.one(x, y, b, 790)
    monkeypatch.setattr(length.oracle, "_scan", lambda _: ())
    with pytest.raises(ValueError, match="prefix scan"):
        length.one(x, y, b, 320)


def test_complete_archive_only(tmp_path, monkeypatch):
    private = tmp_path / "held-privately"
    private.mkdir(mode=0o700)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    header = dict(
        arm="F2",
        step=11778,
        positions=10**10,
        seed=42,
        split="development",
        population="constructed",
        checkpoint="a" * 64,
    )
    monkeypatch.setattr(r, "HERE", tmp_path)
    monkeypatch.setattr(
        r, "bind", lambda *_: (header, [b""] * 40, np.ones(40, np.float64))
    )
    monkeypatch.setattr(r, "append", lambda *_: pytest.fail("model call"))
    h = hashlib.sha256()
    x, f, ids = sample()
    for i, name in enumerate(r.parent.FILES):
        obj = r.prior.encode(i - 1, x, f, ids.tolist()) if i else header
        r.parent.custody.emit(private / name, obj)
        assert r.parent.custody.consume(h, private / name) == obj
    proof = r.run(None, None, None, None, None, private, h.hexdigest(), True)
    path = evidence / "step-11778.json"
    path.write_text(json.dumps(proof, allow_nan=False))
    kwargs = dict(
        root=None,
        pilot=None,
        private=private,
        pins=["d" * 64, "e" * 64],
        checkpoint="a" * 64,
        receipt=h.hexdigest(),
        expected=project.sha(path),
        chain="0" * 64,
    )
    _, _, base = project.checked_input(**kwargs)
    assert np.array_equal(base, np.tile(x[:, [0, 4]], (20, 1, 1)))
    for k in ("checkpoint", "receipt", "expected"):
        with pytest.raises(ValueError):
            project.checked_input(**{**kwargs, k: "b" * 64})
    proof["anchor_comparison"]["cpu_minus_gpu"] = 3
    path.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="replay changed"):
        project.checked_input(**{**kwargs, "expected": project.sha(path)})
    (private / r.parent.FILES[-1]).unlink()
    with pytest.raises(ValueError):
        project.checked_input(**{**kwargs, "expected": project.sha(path)})


def test_join_from_generated_scores(monkeypatch):
    length, cut = 800, 320
    x, y, base = inputs()
    data = [v.tobytes() for _ in range(20) for v in (x, y)]
    scores = np.repeat(base[None, ...], 40, axis=0)
    monkeypatch.setattr(
        project,
        "checked_input",
        lambda **kw: (dict(implementation="b" * 64), data, scores),
    )
    monkeypatch.setattr(project, "LONG", length)
    monkeypatch.setattr(project, "CUT", cut)
    monkeypatch.setattr(project, "geometry", lambda: {"generated_length": length})
    record = project.run(receipt="a" * 64, expected="d" * 64)
    assert record["metrics"]["targets"] == 10240
    assert record["observations"]["first"]["correct_remote"] == 20
    assert record["metrics"]["audit"]["max_dynamic_error"] < 1e-11
    assert record["geometry"] == dict(generated_length=800)
    json.dumps(record, allow_nan=False)

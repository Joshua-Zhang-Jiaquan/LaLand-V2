"""Fresh packet, wrong source, resume and inventory boundaries on invented records."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from loop_effect import worker
from shared_dev import protocol as p


def test_private_restore(tmp_path, monkeypatch):
    generated = [
        ("text", (np.full((2, 16384), i, dtype="<u4"), i // 32, 2 * (i % 32))) for i in range(128)
    ]
    monkeypatch.setattr(p, "inputs", lambda root, kind: iter(generated))
    folder = tmp_path / "run"
    checkpoint = tmp_path / "trial.pt"
    checkpoint.write_bytes(b"mock checkpoint")
    monkeypatch.setattr(worker, "WEIGHTS", worker.sha(checkpoint))
    monkeypatch.setattr(worker, "approved", lambda path: None)
    monkeypatch.setattr(worker, "load", lambda path, root: None)
    monkeypatch.setattr(worker, "identity", lambda part: dict(kind="text", part=part))
    source = worker.identity("4096")
    calls = []

    def score(model, part, label, args):
        calls.append(args[-1])
        return {"observed": int(args[0][0, 0])}

    monkeypatch.setattr(worker, "evaluate", score)
    saved = [
        dict(**stamp, result={"observed": stamp["unit"]})
        for stamp, _ in worker.examples(None, "text")
    ][:125]
    p.payload(folder, source)
    pin = p.persist(folder, source, saved, 125.0)
    args = SimpleNamespace(data=None, out=folder, checkpoint=checkpoint, resume=pin)
    with pytest.raises(ValueError, match="unfinished"):
        worker.run(args, worker.identity("16384"))
    swapped = deepcopy(saved)
    swapped[1], swapped[2] = swapped[2], swapped[1]
    args.resume = p.persist(folder, source, swapped, 125.0)
    with pytest.raises(ValueError, match="row order"):
        worker.run(args, source)
    assert not calls
    args.resume = p.persist(folder, source, saved, 125.0)
    worker.run(args, source)
    assert calls == [58, 60, 62]
    final = worker.sha(folder / "complete.json")
    rows = worker.restore(None, folder, source, final)
    assert [k["result"]["observed"] for k in rows] == list(range(128))
    with pytest.raises(ValueError, match="complete output"):
        worker.run(args, source)
    generated.reverse()
    with pytest.raises(ValueError, match="row order"):
        worker.restore(None, folder, source, final)


def test_join_uses_same_pair():
    def sample(n):
        return [
            dict(
                key=81,
                label="text",
                result=[dict(domain="qa", index=i, **{n: 3.0}) for i in (6, 7)],
            )
        ]

    short = sample("4096")
    full = sample("16384")
    result = worker.merge(short, full)
    assert result[1] == {"4096": 3.0, "16384": 3.0, "domain": "qa", "index": 7}
    full[0]["result"].reverse()
    with pytest.raises(ValueError, match="misaligned"):
        worker.merge(short, full)
    full[0]["key"] = 82
    with pytest.raises(ValueError, match="ordering"):
        worker.merge(short, full)


def test_pins_do_not_require_weights_or_labels(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    versions = [worker.identity(part) for part in worker.PARTS]
    assert len(set(p.digest(v) for v in versions)) == 3
    assert all(
        v["checkpoint"] == worker.WEIGHTS and not v["eligible_for_nomination"] for v in versions
    )
    with pytest.raises(ValueError):
        worker.identity("held")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="CPU"):
        worker.identity("generation")

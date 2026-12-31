import hashlib

import numpy as np
import pytest
from source_65.analysis import DOMAINS, SIZES
from read_paths import run


def trial(j):
    scores = np.full((2, 2, 8, 2, 256), 4.0, dtype=np.float64)
    scores[:, :, 1::2] -= 0.125
    scores[:, 1, 1::2] -= 0.0625
    scores[:, :, 4:, 0] -= 0.03125
    fp32 = scores[:, :, 7].astype(np.float32)
    routes = [[[0, 1] * 8, [2, 3] * 8] for _ in range(2)]
    return run.encode(j, scores, fp32, routes, 0.0), fp32


def test_evidence_rejects_changes():
    item, old = trial(0)
    prior = np.zeros((2, 8, 2, 256))
    prior[:, 1:3] = old
    values, gap, _ = run.decode(0, item, prior)
    assert gap == 0.0
    for changed in (
        dict(item, index=1),
        dict(item, worst=0.000021),
        dict(item, checked=False),
        dict(item, addresses=[[[1, 1] * 8, [2, 3] * 8]] * 2),
        dict(item, addresses=[[[100000, 2] * 8, [1, 2] * 8]] * 2),
    ):
        with pytest.raises(ValueError):
            run.decode(0, changed, prior)
    with pytest.raises(ValueError, match="native"):
        run.decode(0, item, prior + 1)
    corrupted = values.copy()
    corrupted[1, 1, 4, 1] += 1
    with pytest.raises(ValueError, match="pointer"):
        run.decode(0, run.encode(0, corrupted, old, item["addresses"], 0.0), prior)


def test_synthetic_replay_and_conditioning(tmp_path, monkeypatch):
    header = {"source": "generated"}
    labels = [d for d, n in zip(DOMAINS, SIZES, strict=True) for _ in range(n)]
    prior = np.zeros((110, 8, 2, 256))
    chain = hashlib.sha256()
    for j, file in enumerate(run.FILES):
        if j:
            item, old = trial(j - 1)
            prior[2 * j - 2 : 2 * j, 1:3] = old
        else:
            item = header
        run.custody.emit(tmp_path / file, item)
        run.custody.consume(chain, tmp_path / file)
    monkeypatch.setattr(run, "attach", lambda *a: (header, None, labels, prior))
    args = (None, None, 8954, None, None, None, "generated", tmp_path)
    with pytest.raises(ValueError, match="receipt"):
        run.run(*args, replay=True, receipt="0" * 64)
    report, _, _ = run.run(*args, replay=True, receipt=chain.hexdigest())
    assert report["audit"]["checked_dense_terms"] == 32768
    assert report["audit"]["checked_original_terms"] == 112640
    metrics = report["results"]
    assert metrics["linear_length_criterion_met"]
    assert metrics["attribution"]["live_extra"]["all"]["linear"]["mean"] == 0.0625
    assert metrics["attribution"]["off_65536"]["first"]["pointer"]["mean"] == 0.0
    assert metrics["attribution"]["live_65536"]["later"]["pointer"]["mean"] == 0.03125

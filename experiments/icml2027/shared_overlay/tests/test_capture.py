"""Local deterministic checks. No actual model weights or development texts."""

from math import log
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from shared_overlay.capture import Terms, validate
from shared_overlay.run import paths
from shared_overlay import paired
from suffix_cache import engine


def simulate(model):
    n = 32 if model == "Qwen" else 64
    y = torch.arange(256) % 11
    x = torch.arange(256 * 11, dtype=torch.float32).view(256, 11) / 23
    raw = {}
    with Terms() as calls:
        for i, key in enumerate(["Qwen"] if model == "Qwen" else ["F2", "F2_off"]):
            ce = torch.cat(
                [
                    F.cross_entropy(t + i * t, labels, reduction="none")
                    for t, labels in zip(x.split(n), y.split(n), strict=True)
                ]
            )
            raw[key] = (
                ce.double().mean().item() if model == "Qwen" else ce.mean().item()
            )
    return calls, y.tolist(), raw


@pytest.mark.parametrize("model", ["Qwen", "F2"])
def test_preserves_native_mean_and_labels(model):
    calls, y, raw = simulate(model)
    values = calls.finish(model, [0] * 3840 + y, raw)
    assert len(values[model]) == 256
    if model == "F2":
        assert values["F2"] != values["F2_off"]
    with pytest.raises(ValueError, match="shifted"):
        calls.finish(model, y[::-1], raw)
    bad = {**raw, model: raw[model] + 1e-7}
    with pytest.raises(ValueError, match="mean"):
        calls.finish(model, y, bad)
    with pytest.raises(ValueError, match="disagreement"):
        validate(values, bad, model)
    values[model][1] = float("nan")
    with pytest.raises(ValueError, match="FP32"):
        validate(values, raw, model)
    calls.rows.pop()
    with pytest.raises(ValueError, match="incomplete"):
        calls.finish(model, y, raw)


def test_changed_objective_rejected():
    with pytest.raises(ValueError, match="operation"), Terms():
        F.cross_entropy(
            torch.ones((32, 5)), torch.zeros(32, dtype=torch.long), reduction="mean"
        )
    with pytest.raises(ValueError, match="operation"), Terms():
        F.cross_entropy(
            torch.ones((32, 5)),
            torch.zeros(32, dtype=torch.long),
            label_smoothing=0.1,
            reduction="none",
        )


def test_repetitions_and_no_activity():
    # Identical suffixes in half the panel, unique IDs in the rest.
    seq = np.tile(np.arange(4096), (16, 1))
    seq[:8] %= 13
    base = {key: np.full((16, 256), 2.0 + i) for i, key in enumerate(paired.READERS)}
    out, stats = paths(seq, base)
    assert stats["coverage"]["inactive"] == stats["coverage"]["correct"] == 2048
    assert stats["max_abs_loss"] < 1e-10
    for key, x in out.items():
        for name in paired.RULES:
            np.testing.assert_array_equal(x[name][8:], x["base"][8:])
        assert np.all(x["posterior"][:8] < x["base"][:8])
        np.testing.assert_allclose(
            x["fixed"][:8], -np.logaddexp(-x["base"][:8], 0.0) + log(2)
        )
        assert np.all(x["posterior"].sum(1) <= x["fixed"].sum(1) + log(2.0) + 1e-9)


def test_prefix_lookup_independent_of_suffix_and_current():
    seq = np.arange(4096) % 73
    other = seq.copy()
    other[3853:] += 90
    a, b = engine.collect(seq), engine.collect(other)
    assert a[:14] == b[:14] and a[14] != b[14]
    p = np.linspace(0.2, 7.0, 256)
    scores, _ = engine.score(p, seq[-256:], a)
    changed, _ = engine.score(p, other[-256:], b)
    np.testing.assert_array_equal(scores[:, :13], changed[:, :13])
    assert scores[2, 13] < changed[2, 13]


def test_independent_check_detects_corrupt_score(monkeypatch):
    seq = np.tile(np.arange(4096), (16, 1))

    def tamper(p, y, r):
        return np.zeros((3, 256)), 0

    monkeypatch.setattr(engine, "score", tamper)
    with pytest.raises(ValueError, match="replay"):
        paths(seq, {key: np.ones((16, 256)) for key in paired.READERS})

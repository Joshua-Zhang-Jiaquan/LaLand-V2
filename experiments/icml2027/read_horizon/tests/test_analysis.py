"""Synthetic paired panels only."""

import json

import numpy as np
import pytest

from read_horizon import analysis as a


def _panel():
    d, j, b = np.indices((4, 64, 8))
    flags = np.zeros((4, 64, 8, 2), dtype=np.bool_)
    ff = 32 * (5 + d + j / 64 + b / 8)
    rf = ff - 8 * (d + 1) * (j % 4 - 1)
    short = ff.sum(-1) - 256 * (d[:, :, 0] + 1) / 8
    return {"FF": ff, "RF": rf, "FR": ff.copy(), "RR": rf.copy()}, short, flags, flags.copy()


def _draws():
    return np.random.default_rng(20261230).integers(64, size=(10000, 4, 64)).astype(np.uint8)


def test_matched_intervals_and_accounting():
    loss, short, far, changed = _panel()
    # Each document has 1 through 8 affected blocks, with a correlated effect size.
    n = (np.arange(64) % 8 + 1)[None, :, None]
    changed[..., 0] = np.arange(8) < n
    far[..., 0] = changed[..., 0]
    loss["FR"] -= 32 * changed[..., 0] * n / 8
    loss["RR"] -= 32 * changed[..., 0] / 4
    report = a.summarize(loss, short, far, changed)
    json.dumps(report, allow_nan=False)
    assert report["primary"] == "FF_minus_RF" and report["crosscheck"] == dict(
        primary=True, decomposition=True
    )
    assert report["draws"] == 10000 and report["seed"] == 20261230
    group = report["overall"]
    assert (group["documents"], group["blocks"], group["tokens"]) == (256, 2048, 65536)
    assert tuple(report["domains"]) == ("english", "chinese", "math", "qa")
    assert group["cells"]["FF"]["estimate"] == loss["FF"].mean() / 32
    assert group["cells"]["S"]["estimate"] == short.mean() / 256
    scores = group["contrasts"]
    p = scores["FF_minus_RF"]
    assert (p["wins"], p["losses"], p["ties"]) == (128, 64, 64)
    assert p["estimate"] == 0.3125
    assert scores["FF_minus_S"]["estimate"] == 0.3125
    assert (
        scores["interaction"]["estimate"]
        == scores["FF_minus_FR"]["estimate"] - scores["RF_minus_RR"]["estimate"]
    )
    assert sum(scores[t]["estimate"] for t in ("linear", "lexical", "RR_minus_S")) == 0.3125
    assert scores["FF_minus_RR"]["estimate"] == p["estimate"] + scores["RF_minus_RR"]["estimate"]
    assert scores["FR_minus_RR"]["estimate"] == p["estimate"] - scores["interaction"]["estimate"]
    # Independently draw documents. A pooled mean of within-document ratios would be wrong.
    ids = _draws()
    primary = []
    num = np.zeros(10000)
    den = np.zeros(10000)
    for i, g in enumerate(report["domains"].values()):
        j = ids[:, i].astype(np.int64)
        primary.append(((i + 1) * (j % 4 - 1) / 4).mean(1))
        np.testing.assert_allclose(
            g["contrasts"]["FF_minus_RF"]["ci95"], np.percentile(primary[-1], [2.5, 97.5])
        )
        size = j % 8 + 1
        num += (size**2).sum(1) / 8
        den += size.sum(1)
    np.testing.assert_allclose(p["ci95"], np.percentile(np.mean(primary, axis=0), [2.5, 97.5]))
    affected = group["conditional"]["affected"]
    assert affected["blocks"] == 1152 and affected["tokens"] == 36864
    lexical = affected["contrasts"]["FF_minus_FR"]
    assert lexical["estimate"] == 204 / (8 * 36)
    np.testing.assert_allclose(lexical["ci95"], np.percentile(num / den, [2.5, 97.5]))
    zero = group["conditional"]["unaffected"]["contrasts"]["interaction"]
    assert zero["ci95"] == [0, 0] and zero["ties"] == 224


def test_rare_and_absent_changes():
    loss, short, far, changed = _panel()
    changed[0, 0, 0, :] = True
    changed[0, 0, 1, 1] = True
    far[0, 0, 0, :] = True
    loss["FR"][0, 0, 0] += 32
    report = a.summarize(loss, short, far, changed)
    group = report["overall"]
    c = group["counts"]
    assert (c["changed_slots"], c["changed_blocks"], c["changed_documents"]) == (3, 2, 1)
    assert (c["far_slots"], c["far_blocks"], c["changed_without_far_blocks"]) == (2, 1, 1)
    assert c["lost_far_slots"] == 2 and c["far_blocks_by_search"] == dict(FF=1, RF=1, FR=0, RR=0)
    scores = group["conditional"]["affected"]["contrasts"]["FF_minus_FR"]
    assert scores["estimate"] == -0.5 and scores["ci95"] == [-0.5, -0.5] and scores["losses"] == 1
    assert scores["valid_draws"] == int((_draws()[:, 0] == 0).any(1).sum())
    empty = report["domains"]["qa"]["conditional"]["affected"]
    assert empty["documents"] == empty["blocks"] == empty["tokens"] == 0
    assert empty["contrasts"]["lexical"] == dict(
        estimate=None, ci95=None, valid_draws=0, wins=0, losses=0, ties=0
    )
    json.dumps(report, allow_nan=False)


def test_reject_invalid_input():
    loss, short, far, changed = _panel()
    for invalid in (dict(reversed(list(loss.items()))), dict(loss, S=short), dict(loss, RF=short)):
        with pytest.raises(ValueError):
            a.summarize(invalid, short, far, changed)
    for invalid in (short.astype(np.float32), short.T, -short, np.full_like(short, np.nan)):
        with pytest.raises(ValueError):
            a.summarize(loss, invalid, far, changed)
    with pytest.raises(ValueError):
        a.summarize(loss, short, far, changed.astype(int))
    with pytest.raises(ValueError):
        a.summarize(loss, short, far[..., 0], changed)
    far[0, 0, 0, 1] = True
    changed[0, 0, 0, 0] = True
    with pytest.raises(ValueError, match="distant"):
        a.summarize(loss, short, far, changed)


@pytest.mark.parametrize("cell", ["RR", "FR"])
def test_exact_unchanged_check(cell):
    loss, short, far, changed = _panel()
    loss[cell][0, 0, 0] = np.nextafter(loss[cell][0, 0, 0], np.inf)
    with pytest.raises(ValueError, match="unaffected"):
        a.summarize(loss, short, far, changed)


def test_interaction_crosscheck(monkeypatch):
    original = a._resample

    def wrong(*args):
        sums, direct = original(*args)
        sums["linear"][95, 1] += 1
        return sums, direct

    monkeypatch.setattr(a, "_resample", wrong)
    with pytest.raises(ValueError, match="cross-check"):
        a.summarize(*_panel())

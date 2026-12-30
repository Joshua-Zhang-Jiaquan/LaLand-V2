"""Synthetic packet geometry and independent invariants."""

import numpy as np
import pytest
import torch

from read_horizon import worker as w


def sample():
    ref = {"result": {}}
    for n in (4096, 16384):
        ref["result"][str(n)] = [
            dict(
                pairs=[[2 + (n - 4096) // 16, 3 + (n - 4096) // 16] for _ in range(8)],
                native_nll=512.0,
                inactive_nll=448.0,
            )
            for _ in range(2)
        ]
    ref["result"]["16384"][1]["pairs"][7][0] = 41
    return ref


def result():
    return dict(
        block_sums={k: np.full((2, 8), 64.0).tolist() for k in w.ARMS}, inactive=[448.0, 448.0]
    )


def test_rebased_slot_agreement():
    full, short, far, changed = w.geometry(sample())
    assert short[0, 0].tolist() == [770, 771]
    assert full[1, -1].tolist() == [41, 771]
    assert np.array_equal(far, changed) and far.sum() == 1
    pkt = result()
    pkt["block_sums"]["FR"][1][7] = 32.0
    assert w.checked(pkt, sample())[-2:] == (0.0, 0.0)
    pkt["block_sums"]["RR"][0][7] = 32.0
    with pytest.raises(ValueError, match="unchanged"):
        w.checked(pkt, sample())


@pytest.mark.parametrize("v", [-1, 239, 240, 249, 3])
def test_recent_cannot_include_missing_current_or_duplicate(v):
    ref = sample()
    ref["result"]["4096"][0]["pairs"][0][0] = v
    with pytest.raises(ValueError, match="invalid lexical pair"):
        w.geometry(ref)


def test_total_and_inactive():
    for field in ("native_nll", "inactive_nll"):
        bad = sample()
        bad["result"]["16384"][1][field] += 0.000001
        with pytest.raises(ValueError, match="native replay"):
            w.checked(result(), bad)
    f = result()
    f["block_sums"]["FR"][0][0] = float("inf")
    with pytest.raises(ValueError, match="invalid block"):
        w.checked(f, sample())


def test_preserve_per_token_nll(monkeypatch):
    docs = np.zeros((2, 16384), np.int32)
    ref = sample()
    a, b, *_ = w.geometry(ref)
    scores = {k: torch.full((2, 8, 32), 2.0, dtype=torch.float64) for k in w.ARMS}
    monkeypatch.setattr(
        w.scoring, "score", lambda m, d: (scores, torch.from_numpy(a), torch.from_numpy(b))
    )
    assert w.compute(None, docs, ref) == result()
    scores["FR"][0, 0, 0] += 1
    scores["FR"][0, 0, 1] -= 1
    with pytest.raises(ValueError, match="fixed pair"):
        w.compute(None, docs, ref)

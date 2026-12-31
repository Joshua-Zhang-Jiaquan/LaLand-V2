import torch
import pytest
from architecture.copy_read import CopyRead, CopyHead, Terms
from copy_numerics import decomposition, report, stages, chunked


class Stub:
    combine = CopyHead.combine
    loss = CopyHead.loss

    def terms(self, h, read):
        lp = torch.tensor([0.4, 0.2, 0.4]).log().expand(1, 1, 4, 3)
        return Terms(
            lp, torch.full((1, 1, 4), 0.6).log(), torch.full((1, 1, 4), 0.4).log()
        )


def test_duplicate_missing_and_rare():
    rows = torch.full((4, 2051), -4.0, dtype=torch.float32)
    rows[:, 1] = 3.0
    rows[:, 5] = -50.0
    rows[:, 2048] = -44.0
    labels = torch.tensor([1, 2, 5, 2048]).reshape(1, 1, 4)
    ids = torch.tensor([[[1, 1, 5]]])
    read = CopyRead(ids, None, torch.ones_like(ids, dtype=torch.bool))
    selection = torch.ones_like(labels, dtype=torch.bool)
    mix = Stub().combine(rows, None, read, selection)
    explicit = rows.double().softmax(-1) * 0.6
    explicit[:, 1] += 0.24
    explicit[:, 5] += 0.16
    torch.testing.assert_close(mix.double().exp(), explicit, rtol=1e-5, atol=1e-9)
    values = stages(rows, mix, labels.flatten())
    effects = decomposition(
        Stub(), None, read, labels, {k: v.reshape_as(labels) for k, v in values.items()}
    )
    data = report(effects)
    assert all(v["maximum"] < 1e-5 for v in data.values())
    assert data["deployed"]["exceeding"] == 0
    torch.testing.assert_close(
        chunked(mix).double(), mix.double().logsumexp(-1), atol=1e-6, rtol=0
    )


def test_signed_increment_and_strict_threshold():
    r = report(
        dict(
            deployed=torch.tensor([0.0, 0.0002, -0.01], dtype=torch.float64),
            diagnostic=torch.tensor([0.0, 0.5, 0.25]),
        )
    )
    assert r["deployed"]["exceeding"] == 1
    assert r["diagnostic"]["signed_at_peak"] == 0.25
    with pytest.raises(ValueError):
        report(dict(deployed=torch.tensor([float("nan")])))
    with pytest.raises(ValueError):
        chunked(torch.ones(1, 50, dtype=torch.float64))

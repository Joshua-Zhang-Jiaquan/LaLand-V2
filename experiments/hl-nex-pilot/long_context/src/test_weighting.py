import pytest
import torch
from weighting import scales


def test_equal_global_gradient():
    # Eight workers, four accumulation slots, different active counts and no linked data on rank zero.
    w = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    groups = [[], []]
    by_rank = [[] for _ in range(8)]
    for i in range(32):
        kind = int(i % 3 == 1 and i % 8 != 0)
        loss = (w - torch.arange(i + 1, dtype=torch.float64) / 17).square()
        groups[kind].append(loss)
        by_rank[i % 8].append((kind, loss.sum()))
    x, y = map(torch.cat, groups)
    expected = 0.99 * x.mean() + 0.01 * y.mean()
    factor = scales(len(x), len(y))
    actual = sum(sum(value * factor[kind] for kind, value in rank) for rank in by_rank) / 8
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, w, retain_graph=True)[0], torch.autograd.grad(expected, w)[0]
    )


def test_reject_empty_class():
    with pytest.raises(ValueError):
        scales(0, 100)
    with pytest.raises(ValueError):
        scales(5000, 0)

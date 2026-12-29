import torch
import pytest
from analysis_dev.attention import weights, attribution, off, summarize
from model import read_partition, state_of


@pytest.mark.parametrize("zero", [True, False])
def test_exact_and_linear_weights(zero):
    torch.manual_seed(8)
    q = torch.randn(1, 1, 4, 32, 16)
    k, v = torch.randn(2, 1, 1, 2, 80, 16)
    scale = torch.randn(1, 1, 4, 32, 1)
    valid = torch.rand(1, 1, 48) > 0.5
    n = torch.tensor([[80]])
    bank = (state_of(k, v), k[:, :, :, :48], v[:, :, :, :48], valid, n)
    if zero:
        bank = off(bank)
    anchor = (q, k[:, :, :, 48:], v[:, :, :, 48:], scale)
    p = weights(anchor, bank)
    torch.testing.assert_close(p.sum(-1), torch.ones(4, 32))
    assert sum(attribution(p).values()) == pytest.approx(1, abs=1.0e-6)
    hist, rk, rv, mask, cnt = bank
    _, actual = read_partition(
        q,
        hist,
        torch.cat((rk, anchor[1]), 3),
        torch.cat((rv, anchor[2]), 3),
        torch.nn.functional.pad(mask, (0, 32), value=True),
        scale,
        cnt > 0,
    )
    torch.testing.assert_close(p[:, :, 80].mean(), actual)
    assert (p[:, :, :48][:, :, ~mask[0, 0]] == 0).all()
    if zero:
        assert (p[:, :, 80] == 0).all()


def test_paired():
    item = {
        k: dict(nll=float(i), first=float(i), layers=[dict(local=1.0)])
        for i, k in enumerate(("learned", "oracle", "wrong", "l_off", "all_off"))
    }
    rows = {(d, j): item for d in range(2) for j in range(20)}
    assert summarize(rows)["contrasts"]["wrong_minus_oracle"] == {"mean": 1.0, "ci95": [1.0, 1.0]}
    rows.pop((1, 0))
    with pytest.raises(ValueError, match="40"):
        summarize(rows)

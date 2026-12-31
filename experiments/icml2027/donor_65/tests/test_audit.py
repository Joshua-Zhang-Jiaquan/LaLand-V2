import numpy as np
import pytest
import torch

from cycle_four.model import make
from donor_65 import aggregate, members, score
from donor_65.run import pack, unpack


def test_membership_boundaries():
    n = members.TOTAL
    assert members.describe([n])["complete65"] == 1
    assert members.describe([n - 4096, 4096])["kind"] == "local"
    assert members.describe([n - 4097, 4097])["kind"] == "extends"
    assert members.describe([n - 257, 1, 256])["remote_targets"] == 0
    c = members.describe([n - 32, 32])
    assert c["kind"] == "crossing" and c["remote_targets"] == 224
    for wrong in ([n - 1], [n, 0], [n - 1, True]):
        with pytest.raises(ValueError):
            members.describe(wrong)


def test_reciprocity_and_conservation():
    x = np.ones((40, 13, 256), dtype=np.float64)
    x[:, 3] = 0.95
    x[:, 4] = 0.98
    x[:, 5] = 0.96
    x[:, 6] = 0.97
    x[:, 7] = 0.99
    flags = np.zeros((40, 5, 8), dtype=bool)
    reference = np.column_stack((np.ones(40), np.full(40, 0.95)))
    labels = [dict(kind="local")] * 40
    result = aggregate.analyze(x, flags, labels, reference)
    assert result["eligible_interpretation"]
    assert result["sign_reference"]["extreme"] == 2
    assert aggregate.sign_sensitivity(np.zeros((2, 10)))["two_sided"] == 1
    expected = dict(
        gain=0.05,
        copy=0.03,
        address=-0.01,
        linear=0.02,
        residual=0.01,
        live_address=0.01,
        fixed_pair=0.04,
    )
    for name, value in expected.items():
        for prefix in ("identity_", "original_"):
            np.testing.assert_allclose(
                result["effects"]["all"][prefix + name]["ci95"], [value] * 2, atol=1e-12
            )
    reference[3, 1] += 0.11
    assert not aggregate.analyze(x, flags, labels, reference)["eligible_interpretation"]
    with pytest.raises(ValueError):
        aggregate.split(x[:10])


def test_receipts():
    sample = [
        (np.ones((13, 256), dtype=np.float32), np.zeros((5, 8), dtype=bool))
        for _ in range(2)
    ]
    item = pack(1, sample)
    a, b = unpack(1, item)
    assert a.shape == (2, 13, 256) and b.shape == (2, 5, 8)
    with pytest.raises(ValueError):
        unpack(0, item)
    with pytest.raises(ValueError):
        unpack(1, dict(item, payload="aGVsbG8="))


def test_identical_remote_prefixes_tiny(monkeypatch):
    for key, n in (("REMOTE", 4096), ("CROP", 4608), ("SHORT", 512)):
        monkeypatch.setattr(score, key, n)
    torch.manual_seed(42)
    model = make("F2", "tiny").eval()
    x = torch.randint(0, 96, (2, 4608))
    x[1, :4096] = x[0, :4096]
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        rows = score.score(model, x, audit=True)
    for values, flags in rows:
        np.testing.assert_array_equal(values[3:8], values[8:])
        np.testing.assert_array_equal(flags[1:3], flags[3:])

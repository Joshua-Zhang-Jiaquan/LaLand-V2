import numpy as np
import pytest
import torch

from pointer_posterior.crop import report, contrasts
from pointer_posterior.crop.run import verify, prior, resolve, W
from cued_65.check import resolve as full_resolve


def test_change_measured_after_matching():
    a = np.full((40, 6, 8, 32), 5.0)
    b = a.copy()
    a[:, 4] = 4.0
    b[:, 0] -= 1
    b[:, 1] -= 1
    result = report(a, b, np.full((40, 8, 32), 4.0))
    assert result["absolute"]["static"] and result["relative"]["static"]
    assert not result["absolute"]["native"]
    for key, mean in {
        "length_static": 1,
        "length_native": -1,
        "extra_static": 2,
        "mix_by_length": 0,
        "gain65_static": 0,
    }.items():
        val = result["results"][key]
        assert val["mean"] == pytest.approx(mean)
        assert val["ci95"] == pytest.approx([mean, mean])
    assert result["primary_sign"]["extreme"] == 2
    assert result["results"]["length_static"]["positive"] == 20


def test_contrast_signs_follow_probability():
    a = np.full((40, 6, 8, 32), 4.0)
    b = a.copy()
    b[:, 1] -= 1
    eff = contrasts(a, b, np.ones((40, 8, 32)))
    gain = np.log((np.e + 1) / 2)
    np.testing.assert_allclose(eff["mix_by_length"], gain)
    np.testing.assert_allclose(
        eff["reset_by_length"], eff["reset_advantage65"], atol=1e-13
    )
    np.testing.assert_array_equal(eff["reset_by_length"][:, :, 0], 0)
    with pytest.raises(ValueError):
        contrasts(a[:-1], b, np.ones((40, 8, 32)))
    with pytest.raises(ValueError):
        contrasts(a, b, np.ones((20, 8, 32)))


def test_short_prefix_resolution_does_not_change_full_reader():
    x = (torch.arange(W, dtype=torch.long) * 11) % 337
    a, b, c = resolve(x)
    assert a.shape == (8, 3) and b.shape == (1, 8, 2) and c.shape == (1, 8, 2)
    with pytest.raises(ValueError):
        full_resolve(x)


def test_receipt_and_audit_enforced():
    x = np.full((2, 6, 8, 32), 4.0)
    a = dict(
        native_reference=True,
        routing="test",
        changed=0,
        denoise=1,
        logits=4,
        projected=256,
        max_deployment_delta=0.0,
    )
    schedule = [("test", np.zeros(8, dtype=bool), None)] * 40
    r = prior.packet(2, x, [a, a])
    np.testing.assert_array_equal(verify(2, r, schedule), x)
    with pytest.raises(ValueError, match="pair header"):
        verify(1, r, schedule)
    a["routing"] = "other"
    with pytest.raises(ValueError, match="invalid route"):
        verify(2, r, schedule)

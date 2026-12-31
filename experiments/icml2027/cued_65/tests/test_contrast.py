import numpy as np
import pytest

from cued_65 import contrast


def programmed():
    x = np.zeros((40, 13, 256), np.float64)
    x[:, 0] = 5
    x[:, 1] = 3
    x[:, 3] = 6
    x[:, 4] = 3
    x[:, 5] = 4
    x[:, 6] = 1
    x[:, 8] = 7
    x[:, 9] = 4
    x[:, 10] = 5
    x[:, 11] = 3
    flags = np.zeros((40, 2, 8, 3), np.bool_)
    flags[:, 0, ::2, 0] = True
    flags[:, 1, :2, 0] = True
    return x, flags


def test_whole_block_routes():
    x, f = programmed()
    g = contrast.reconstruction(x, f[..., 0])
    assert g.shape == (40, 2, 2, 256)
    assert np.all(g[:, 0, 0, :32] == 4)
    assert np.all(g[:, 0, 0, 32:64] == 6)
    assert np.all(g[:, 1, 1, :64] == 3)
    assert np.all(g[:, 1, 1, 64:] == 4)
    assert np.array_equal(contrast.reconstruction(x[0], f[0, :, :, 0]), g[0])


def test_exact_repair_and_interaction():
    x, f = programmed()
    data = contrast.aggregate(x, f)
    assert data["positive_pairs"] == 20 and data["original_repair_sign"]["extreme"] == 2
    for part in ("all", "first", "later"):
        v = data["contrasts"]["live"][part]
        assert v["repair"]["mean"] == 1 and v["short_minus_cued"]["mean"] == 0
        assert v["identity_change"]["mean"] == 0.5
        assert data["contrasts"]["off"][part]["identity_change"]["mean"] == 0.75
    assert data["decisions"]["original"]["local"] == 160
    assert data["decisions"]["donated"]["redirects"] == 80


def test_no_changes_and_bad_inputs():
    x, f = programmed()
    f[:] = False
    out = contrast.aggregate(x, f)
    assert out["ties"] == 20 and out["original_repair_sign"]["two_sided"] == 1
    f[0, 0, 2] = True
    with pytest.raises(ValueError, match="supported"):
        contrast.aggregate(x, f)
    with pytest.raises(ValueError, match="wrong paired"):
        contrast.aggregate(x[:, :-1], f)
    with pytest.raises(ValueError, match="misaligned"):
        contrast.reconstruction(x, f)

import numpy as np
import pytest
from capped_memory.stats import aggregate


def fixture():
    m = np.full((40, 2, 256), 3.0)
    s = m[:, 0].copy()
    x = np.full((40, 2, 2, 3, 2, 256), 3.0)
    return x, m, s


def test_identity_swap_does_not_mean_context_gain():
    x, m, s = fixture()
    x[:, 1, :, :, 0] += 1
    r = aggregate(x, m, s)
    assert not any(r["decision"].values())
    assert r["scores"]["cue_live"]["capped_swap"]["mean"] == 1
    assert r["scores"]["native_off"]["capped_swap"]["mean"] == 0
    assert r["scores"]["cue_live"]["gain_change"]["tied"] == 20


def test_success_and_control_are_distinct():
    x, m, s = fixture()
    x[:, 0, 1, 1, 0] -= 1.0
    x[:, 1, 1, 1, 0] -= 0.25
    r = aggregate(x, m, s)
    assert all(r["decision"].values()) and r["sign"]["extreme"] == 2
    assert r["scores"]["cue_live"]["remote_by_history"]["mean"] == pytest.approx(0.75)
    assert r["scores"]["cue_live"]["gain_change"]["mean"] == pytest.approx(-0.75)
    assert r["scores"]["native_live"]["capped_gain"]["tied"] == 20
    x[:, 0, 1, 2, 0] -= 1.5
    assert not aggregate(x, m, s)["decision"]["older_contribution"]
    m[:, 1] -= 1.25
    assert not aggregate(x, m, s)["decision"]["long"]


def test_reject_wrong_arrays():
    x, m, s = fixture()
    x[3, 1, 1, 2, 1, 12] = np.nan
    with pytest.raises(ValueError, match="invalid NLL"):
        aggregate(x, m, s)

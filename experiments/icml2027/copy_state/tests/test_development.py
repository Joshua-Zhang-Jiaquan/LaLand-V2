import numpy as np
import pytest

from copy_state.controls import ALL
from copy_state.development import effects, fixed, TOTAL
from historical_reader import authenticated_fits, ORIGINAL, ROOT
from hashlib import sha256


def test_binding_and_paired_shift_sign():
    controls = {"B", "C", "D", "Slot", "Last", "Gate"}
    assert set(authenticated_fits()) == controls
    host = (ROOT / "cycle_four" / "review.py").read_bytes()
    if sha256(host).hexdigest() == ORIGINAL:
        assert set(fixed()) == controls
    else:
        with pytest.raises(ValueError, match="training fit or verification mismatch"):
            fixed()
    values = {
        w: {k: np.full((TOTAL, 8, 32), 4.0, dtype=np.float64) for k in ALL}
        for w in ("4K", "16K")
    }
    values["16K"]["D"][:, :, 1:] -= 0.125
    gpu = np.full((TOTAL, 2), 4.0, dtype=np.float64)
    data = effects(values, gpu)["effects"]
    for width, key in [
        ("16K", "C_minus_D"),
        ("16K_minus_4K", "A_minus_D"),
        ("4K_minus_16K", "D"),
    ]:
        np.testing.assert_allclose(
            data[width]["all"][key]["ci95"], [0.125 * 31 / 32] * 2, atol=1e-12
        )
    assert data["16K"]["first"]["D_zero_minus_D"]["mean"] == 0
    values["16K"]["D"][0, 0, 0] -= 0.01
    with pytest.raises(ValueError, match="initial"):
        effects(values, gpu)

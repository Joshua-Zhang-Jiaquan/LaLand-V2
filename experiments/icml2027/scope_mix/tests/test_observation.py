import numpy as np
import pytest
import torch

from cycle_four.model import make
from source_131 import observation as previous
from scope_mix.observation import measure, equal
from window_gain import digest


def test_equal_copy_mix():
    a = np.array([0.05, 1000.0, 0.6])
    raw, odds = equal(a, a)
    np.testing.assert_allclose(raw["posterior"], a, rtol=0, atol=1e-12)
    assert not np.any(odds)
    b = np.array([0.7, 0.2])
    calc = equal(a[:2], b)[0]["posterior"]
    np.testing.assert_allclose(calc, -np.log((np.exp(-a[:2]) + np.exp(-b)) / 2))


def test_replays_full_and_cropped_lookups():
    torch.manual_seed(42)
    model = make("F2", "tiny").eval()
    ids = torch.randint(0, 38, (2, 12288))
    # A deliberately near-exact query in an older page, followed by local distractors.
    ids[0, 2000:2016] = ids[0, -272:-256]
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        old, flags, routes = previous.measure(model, ids, audit=True, tail=4096)
        ref = old.reshape(2, 18, 8, 32)
        scores, changed, audits = measure(
            model, ids, ref, digest(routes), tail=4096, audit=True
        )
        assert changed.any()
        np.testing.assert_array_equal(changed, flags[:, [2, 5]])
        assert scores.shape == (2, 2, 4, 8, 32) and len(audits) == 4
        for a in audits:
            assert a["verified_primary"] and a["mutations_checked"] == 1
            assert a["norm_error"] < 1e-12 and a["probability_error"] < 1e-12
        damaged = ref.copy()
        damaged[:, 4] += 1
        with pytest.raises(ValueError, match="native likelihood"):
            measure(model, ids, damaged, digest(routes), tail=4096)
        with pytest.raises(ValueError, match="translated"):
            measure(model, ids, ref, "c" * 64, tail=4096)

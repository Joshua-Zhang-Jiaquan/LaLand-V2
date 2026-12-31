import numpy as np
import pytest

from source_131 import analysis as a


def setup():
    x = np.full((72, 18, 256), 5.0)
    flags = np.zeros((72, 7, 8), np.bool_)
    labels = ["en"] * 6 + ["math"] * 66
    repeats = [[("absent", "absent") for _ in range(8)] for _ in range(72)]
    repeats[0][0] = ("local", "absent")
    repeats[-1][1] = ("absent", "exchanged")
    return x, flags, labels, repeats


def test_weight_each_pair_once_and_keep_all_targets():
    x, flags, labels, repeats = setup()
    x[:, 4] -= 0.25
    x[:, 6] += 0.25
    x[:, 16] += 0.5
    x[::2, 11] += 1
    x[1::2, 11] -= 1
    r = a.report(x, flags, labels, repeats)
    assert r["native_both_positive"] and r["linear_interpretable"]
    assert r["targets"] == 18432 and r["repetition"]["neither"]["blocks"] == 574
    for group in ("all", "first", "later"):
        t = r["effects"][group]
        assert t["live_length"]["mean"] == 0.25
        np.testing.assert_allclose(t["live_identity"]["ci95"], [0.25, 0.25])
        assert t["linear"]["mean"] == 0.5
        assert t["live_feedback_length"]["mean"] == 0.5
        assert t["live_feedback_identity"]["mean"] == 0.5
        assert t["pointer_identity"]["mean"] == 0.25
    assert r["routes"]["original"]["exchanged"]["means"] is None


def test_requires_both_evidence_checks_and_all_decoder_inputs():
    x, flags, labels, repeats = setup()
    x[:, 0] += 1
    flags[4, 6, 2] = True
    r = a.report(x, flags, labels, repeats)
    assert not r["native_both_positive"] and not r["linear_interpretable"]
    assert r["zero_control"]["targets_different"] == 0
    assert r["zero_control"]["blocks_with_changed_input"] == 1
    flags.fill(False)
    x[1, 17, 31] += 1
    assert not a.zero_control(x, flags)["exact"]
    assert a.effects(x)["linear"][1, 31] == -1


def test_delta_keeps_domains_and_target_slots():
    x, flags, labels, repeats = setup()
    y = x.copy()
    y[:6, 11, ::32] += 3
    y[6:, 11, ::32] += 1
    r = a.change(x, flags, y, flags, labels, repeats)
    assert r["effects"]["later"]["live_identity"]["mean"] == 0
    first = r["effects"]["first"]["live_identity"]
    assert first["by_domain"] == {"en": 3, "math": 1}
    np.testing.assert_allclose(first["ci95"], [7 / 6] * 2)
    assert r["effects"]["all"]["live_identity"]["mean"] == pytest.approx(7 / 192)
    np.testing.assert_allclose(a.matrix().sum(1), 1)


def test_rejects_bad_regions_or_layout():
    x, flags, labels, repeats = setup()
    flags[0, 3, 7] = True
    with pytest.raises(ValueError, match="nonlocal"):
        a.report(x, flags, labels, repeats)
    flags.fill(False)
    with pytest.raises(ValueError, match="different domains"):
        a.report(x, flags, labels[::-1], repeats)
    x[1, 5, 2] = np.nan
    with pytest.raises(ValueError, match="invalid intervention"):
        a.report(x, flags, labels, repeats)

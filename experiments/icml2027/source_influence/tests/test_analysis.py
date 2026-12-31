import numpy as np
import pytest

from source_influence import analysis as a


def test_signed_contrasts_include_a_penalty_and_two_disjoint_gains():
    observed = np.array([[3.0, 2.0, 2.1, 0.7, 0.9, 3.1, 0.2, 0.1]])
    np.testing.assert_allclose(a.vector(observed), [[0.9, -0.1, 1.0, 0.1, 1.0]])


def test_direct_redraw_and_jackknife_parity_all_omissions():
    y = np.random.default_rng(17).normal(size=(a.N, 5))
    indices = a.recheck.draws()
    for label, mask, weights in a.resamples():
        summary = a.describe(y[mask], weights)["gain_16"]
        expected = y[indices[:, mask], 1].mean(1)
        assert np.all(mask[indices[:, mask]])
        assert summary["ci95"] == pytest.approx(np.quantile(expected, [0.025, 0.975]))
        drop = [
            y[mask & (np.arange(len(y)) != i), 1].mean() for i in np.flatnonzero(mask)
        ]
        assert summary["drop_one_range"] == pytest.approx([min(drop), max(drop)])
        assert summary["positive_pairs"] == int((y[mask, 1] > 0).sum())


def test_heterogeneity_is_kept_inside_reciprocal_pairs_and_pointer_pairing():
    x = np.zeros((2, 55, 2, 8, 2, 8, 32), dtype=np.float32)
    x[:, :, 0, 0, :, :, :] = 1
    x[:, :, 1, 2, :, :, :] = 1
    x[0, 16:23, 0, 0, 0, :, :] = 3
    stats = a.analyze(x)
    assert stats["zh"]["pairs"] == 48

    def compare(k):
        return stats[k]["statistics"]["live_minus_off"]["F2_minus_F1"]["gain_4"]

    assert compare("all")["positive_pairs"] == 7
    assert compare("all")["mean"] == pytest.approx(7 / 55)
    assert compare("all")["ci95"] == pytest.approx([7 / 55, 7 / 55])
    assert compare("zh")["mean"] == 0
    assert compare("zh")["equal_pairs"] == 48
    for k in ("qa", "en", "math"):
        assert compare(k)["mean"] == pytest.approx(7 / 39)
    x[0, 0, 0, 0, 0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="invalid input scores"):
        a.analyze(x)


def test_bad_aggregate_refused_before_reading_private_archive(tmp_path):
    report = tmp_path / "report.json"
    report.write_text("{}")
    with pytest.raises(ValueError, match="metadata changed"):
        a.run(tmp_path / "absent", report)

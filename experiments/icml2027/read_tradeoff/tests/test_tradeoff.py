import numpy as np
import pytest

from read_tradeoff import reweight, contrast


def fixture():
    seq = np.arange(65536, dtype=np.uint32)[None, :]
    raw = np.zeros((1, 2, 8, 2, 256), dtype=np.float64)
    raw[:, :, :, 1] = 500.0
    for j in range(2):
        raw[:, j, 0, 0] = 9 - j * 3
        raw[:, j, 7, 0] = 7 - j * 4
    return seq, raw


def test_abstention_is_exact_and_axes_are_explicit():
    data, audit = reweight(*fixture())
    assert len(data) == 12 and audit["posterior_scores"] == 8 * 256
    for k, v in data.items():
        assert np.array_equal(v, data[k.rsplit("_", 1)[0] + "_none"])
    out = contrast(data)
    for k, n in (
        ("regret", 6),
        ("context_two_65", 4),
        ("context_one_none", 3),
        ("second_16_65", 2),
        ("cache_gain", 0),
        ("advantage_vs_plain", -6),
    ):
        assert np.all(out[k] == n)


def test_lookup_can_use_older_history_without_neural_extension():
    seq, raw = fixture()
    seq[0, -260:] = seq[0, :260]
    data, _ = reweight(seq, raw)
    assert np.array_equal(data["16_one_16"], data["16_one_none"])
    assert np.all(data["16_one_65"] < data["16_one_none"])
    assert np.all(contrast(data)["cache_gain"] > 0)
    assert data["16_one_65"][0, 0] == pytest.approx(-np.log(0.25 + 0.75 * np.exp(-9)))
    assert data["65_two_65"][0, 0] == pytest.approx(-np.log(0.25 + 0.75 * np.exp(-3)))


def test_spliced_histories_do_not_see_the_future():
    seq, raw = fixture()
    seq[0, -260:] = seq[0, :260]
    old, _ = reweight(seq, raw)
    seq[0, -100:] = 1
    raw[:, :, :, :, -100:] = 0.1
    other, _ = reweight(seq, raw)
    for k in old:
        assert np.array_equal(old[k][:, :156], other[k][:, :156])


def test_rejects_missing_or_crossed_samples():
    seq, raw = fixture()
    with pytest.raises(ValueError):
        reweight(seq[:, :16384], raw)
    with pytest.raises(ValueError):
        reweight(seq, raw.transpose(0, 2, 1, 3, 4))
    grid, _ = reweight(seq, raw)
    key = "16_two_65"
    grid[key] = grid[key][:, :-1]
    with pytest.raises(ValueError):
        contrast(grid)
    del grid[key]
    with pytest.raises(ValueError):
        contrast(grid)

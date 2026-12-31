"""Synthetic checks for the paired scope-by-read transfer diagnostic."""

import numpy as np
import pytest

import read_cost_131 as study
from read_cost_131 import run


def example():
    # Differences between queries depend on neural width, without dependence on cache.
    x = np.zeros((36, 2, 4, 4, 256), dtype=np.float64)
    x += np.array([4.0, 3.0, 3.5, 3.25])[None, None, :, None, None]
    x += np.array([0.2, 0.05, 0.0, 0.1])[None, None, None, :, None]
    return x


def test_both_paths_and_signs():
    sample = example()
    table = study.summarize(sample)
    m = table["scores"]["full"]
    assert m["regret"]["mean"] == 0.75
    assert m["remove_at_65"]["mean"] == 1.0
    assert m["remove_at_131"]["mean"] == 0.25
    assert m["shorten_at_one"]["mean"] == 0.5
    assert m["shorten_at_two"]["mean"] == -0.25
    assert m["interaction"]["mean"] == 0.75
    assert table["both_lower_positive"] is True
    assert table["scores"]["short_one"]["identity"]["mean"] == pytest.approx(0.1)
    sample[:, :, 0, 3] = sample[:, :, 0, 2]
    assert not study.summarize(sample)["both_lower_positive"]


def test_pair_and_domain_balance():
    d = np.zeros((36, 2, 256))
    d[:3, 0] = 4
    d[:3, 1] = -2
    m = study.paired(d, study.draws())
    assert m["by_domain"] == {"en": 1.0, "math": 0.0}
    assert m["positive"] == 3 and m["negative"] == 0 and m["ties"] == 33
    np.testing.assert_allclose(m["ci95"], 1 / 12)


def test_pair_cancels_and_matched_change():
    x = example()
    x[0, 0, 0, 2] += 1
    x[0, 1, 0, 2] -= 1
    r = study.summarize(x, x.copy())
    assert r["scores"]["full"]["regret"]["ci95"] == [0.75] * 2
    assert all(
        cell["ties"] == 36 and cell["ci95"] == [0.0, 0.0]
        for values in r["change"].values()
        for cell in values.values()
    )
    z = x.copy()
    z[:, :, 0, 2] += 1
    assert study.summarize(z, x)["change"]["full"]["regret"]["ci95"] == [1.0, 1.0]


def test_encoding_and_overlap():
    rng = np.random.default_rng(991)
    parts = [rng.random((36, 2, 2, 256)) for _ in range(2)]
    caches = [rng.random((36, 2, 2, 4, 3, 256)) for _ in range(2)]
    y = run.encode(*parts, *caches)
    study.checked(y)
    for i in range(4):
        np.testing.assert_array_equal(y[:, :, i, 0], parts[1 - i % 2][:, :, i // 2])
        for scope in (1, 2, 3):
            np.testing.assert_array_equal(
                y[:, :, i, scope], caches[1 - i % 2][:, :, i // 2, scope, 2]
            )
    # Corrupting a nominal cache (not in this comparison) cannot affect a result.
    for v in caches:
        v[:, :, :, 0] += 7.0
    assert np.array_equal(y, run.encode(*parts, *caches))


def test_bad_reference_rejected():
    d = study.paired(np.zeros((36, 2, 256)), study.draws())
    run.compare(d, d)
    for field, value in (
        ("mean", 0.001),
        ("ci95", [0.0, 1.0]),
        ("by_domain", {"en": -1.0, "math": 1.0}),
    ):
        with pytest.raises(ValueError):
            run.compare(dict(d, **{field: value}), d)


def test_wrong_shape_or_precision():
    x = example()
    for bad in (
        x[:-1],
        x[:, 1:],
        x[:, :, :3],
        x[:, :, :, :3],
        x[..., 1:],
        x.astype(np.float32),
        np.ma.masked_array(x),
    ):
        with pytest.raises(ValueError):
            study.effects(bad)
    for value in (np.nan, np.inf, -1e-7):
        x[35, 1, 0, -1, -1] = value
        with pytest.raises(ValueError):
            study.effects(x)


def test_work():
    t = study.workload()
    assert t["short_one"]["clean_neural_prefix"] == 65280
    assert t["long_two"]["clean_neural_prefix"] == 130816
    assert (
        t["short_one"]["historical_passes"] == 8
        and t["long_two"]["historical_passes"] == 16
    )
    assert all(
        u["scored_blocks"] == 8
        and u["scored_targets"] == 256
        and u["full_index_initial"] == 130816
        for u in t.values()
    )

import pytest

from numerics import cache, exclusion


def test_direct_exclusion_and_guard():
    result = exclusion.measure("adversarial", 17)
    assert result["fp64_reference"] > 0
    for k in ("evicted_mass", "positive_replay"):
        assert result[k] == pytest.approx(result["fp64_reference"], rel=5e-6)
    assert result["max_guarded_read_abs_vs_fp64"] < 1e-5
    if result["raw_mass"] <= 0:
        # Preserve the failure as an observable signal. A later safe implementation
        # should also pass this test when its output agrees with explicit exclusion.
        assert (
            result["guard_flags"]
            and result["negative_coordinates"] + result["zero_coordinates"] > 0
        )
    else:
        assert result["guard_flags"] or result["max_relative_mass"] < 1e-4


@pytest.mark.parametrize("kind", ["initial", "decay", "contrast"])
def test_random_prefix(kind):
    r = exclusion.aggregate(kind, 2)
    assert r["queries"] == 320 and r["mass_coordinates"] == 256
    assert r["max_replay_relative_mass"] < 5e-6 and r["max_guarded_read_abs_vs_fp64"] < 1e-5
    assert r["negative_queries"] == r["zero_queries"] == 0


def test_cache_footprint():
    assert cache.dense_projection("200m", 262144)["concatenated_prefix_kv_gib"] == 110.25
    assert cache.dense_projection("200m", 524288)["concatenated_prefix_kv_gib"] == 444.5
    assert cache.dense_projection("1b", 524288)["concatenated_prefix_kv_gib"] == 1143.0
    test = cache.retained(segments=4)
    assert test["unique_storage_bytes"] > 0

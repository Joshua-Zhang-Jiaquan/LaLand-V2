"""Independent arithmetic checks against the public training cursor and attention geometry."""

import math

import pytest

from costing.budget import CARDS, STAGES, dense_work, scenario


def test_matches_training_schedule_and_long_sum():
    from data import schedule

    assert [(n, b) for n, count, b in STAGES for _ in range(count)] == [
        (n, b) for _, n, b in schedule()
    ]
    s = scenario()
    assert s["training_positions"] == 10**10
    assert sum(r["positions"] for r in s["stage_rows"][2:]) == 5368709120
    assert s["training_h100_hours_per_run"] == pytest.approx(177.0761887)
    assert s["minimum_long_positions_per_second"] == pytest.approx(40394.21085)
    assert s["within_phase_budget"]
    t = scenario("1b")
    assert t["minimum_long_positions_per_second"] == pytest.approx(24253.32447)
    assert t["training_h100_hours_per_run"] > 1000
    assert not t["within_phase_budget"]


def test_rates_are_weighted_by_positions_and_reserve_is_inclusive():
    rates = (20000, 40000, 50000, 80000)
    s = scenario("1b", packed=80000, long_rates=rates, overhead=0.25)
    expected = 5 / (2 / 20000 + 1 / 40000 + 1 / 50000 + 1 / 80000)
    assert s["assumed_effective_long_positions_per_second"] == pytest.approx(expected)
    target = s["minimum_long_positions_per_second"]
    assert sum(r["wall_hours_at_common_rate"] for r in s["stage_rows"][2:]) == pytest.approx(
        s["long_wall_hours_available"]
    )
    for r in s["stage_rows"][2:]:
        sec = r["seconds_per_update_at_common_rate"]
        assert sec * target == pytest.approx(r["width"] * r["global_rows"])
    exact = scenario("1b", packed=80000, long_rates=[target] * 4, overhead=0.25)
    assert exact["phase_h100_hours_including_overhead"] == pytest.approx(1600)
    assert exact["training_wall_hours"] == pytest.approx(1600 * 0.75 / (2 * CARDS))
    failed = scenario(packed=500, long_rates=[1e5] * 4)
    assert not failed["within_phase_budget"] and failed["minimum_long_positions_per_second"] is None


@pytest.mark.parametrize(
    "bad",
    [
        {"overhead": 1},
        {"overhead": -0.1},
        {"packed": math.nan},
        {"long_rates": [1, 2]},
        {"long_rates": [1, 2, 3, 0]},
    ],
)
def test_bad_rates(bad):
    with pytest.raises(ValueError):
        scenario(**bad)


def test_dense_projection_is_attention_only():
    cost = dense_work()
    assert sum(r["fused_forward_backward"] for r in cost) / 1e18 == pytest.approx(141.2335578)
    for size, layers, heads, expected in (("200m", 28, 10, 7), ("1b", 36, 24, 18)):
        item = dense_work(size)[-1]
        n = item["width"]
        pairs = n * (n + 1) // 2
        assert item["forward"] == 128 * 16 * layers * heads * 4 * pairs * 64
        assert item["final_bf16_kv_gib"] == expected

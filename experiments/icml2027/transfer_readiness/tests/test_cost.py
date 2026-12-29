import math

import pytest

from costing import budget
from evaluation import decision
from transfer_readiness import cost


def test_stream_alignment_and_projected_shortfall():
    out = cost.project(target=800, bands=[0, 0.5, 1])
    assert not out["measured"] and not out["forecast_within_phase"]
    assert not out["forecast_within_five_days"]
    assert out["forecast_including_reserve"] == pytest.approx(2659.7268578540193)
    assert out["minimum_common_long_node_rate"] == pytest.approx(24255.066977403192)
    assert out["projected_common_524k_band_possible"]
    assert not out["projected_524k_band_possible_within_target_ceiling"]
    assert not out["projected_match"]["both_exposed_524k"]
    assert out["necessary_target_window"]["nonempty"] is False
    assert out["necessary_target_window"]["through_inclusive"] == 800
    assert out["necessary_target_window"]["after_exclusive"] == pytest.approx(880.737564)
    row = out["role"]["candidate"]
    assert row["stage_end_hours"][3] > 800
    difference = (1 / row["rates"][1] - 1 / row["rates"][0]) * 15936 * 16 * 8 / 3600
    assert row["update_hours"] == pytest.approx(
        budget.scenario("1b")["training_h100_hours_per_run"] + difference
    )


def test_exact_crossing_straddles_last_boundary_and_end():
    speed = (100000,) * 6
    speeds = dict.fromkeys(cost.ROLES, speed)
    clock = cost._clock(speed)

    def at(x):
        return cost.project(speeds=speeds, target=x, bands=[0, 0.5, 1])["projected_match"]

    target = clock[11650]
    assert not at(target)["matched"]
    first = at(math.nextafter(target, math.inf))
    assert first["matched"] and first["crossing"]["candidate"]["step"] == 11651
    final = at(clock[-1])
    assert final["matched"] and final["crossing"]["control"]["band"] == 1
    assert not at(math.nextafter(clock[-1], math.inf))["matched"]
    for step in (1, 8833, 8834, 8835, 10882, 11394, 11650, 11651, 11714, 11778):
        observed = at(clock[step])["crossing"]["control"]
        actual = decision.exposure(step)
        assert (
            observed["positions"] == actual["positions"] and observed["stage"] == actual["stage"]
        )
        assert observed["band"] == int(actual["stage_fraction"] >= 0.5)


def test_matching_by_hours_can_fail_even_in_terminal_stage():
    a = (100000,) * 6
    b = (100000,) * 5 + (200000,)
    target = cost._clock(a)[11690]
    out = cost.project(speeds=dict(candidate=a, control=b), target=target, bands=[0, 0.5, 1])
    assert (
        out["forecast_within_phase"] and out["projected_524k_band_possible_within_target_ceiling"]
    )
    match = out["projected_match"]
    assert match["both_exposed_524k"] and match["relative_difference"] < 0.02
    assert not match["matched"]
    out = cost.project(speeds=dict(candidate=a, control=(200000,) * 6), bands=[0, 1], target=801)
    assert not out["projected_common_524k_band_possible"] and out["target_alone_exceeds_phase"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target": 0, "bands": [0, 1]},
        {"target": 1},
        {"bands": [0, 0.5, 0.5, 1]},
        {"tolerance": 0.03},
        {"reserve": True},
        {"reserve": math.nan},
        {"speeds": {"candidate": [1] * 6}},
        {"speeds": dict.fromkeys(cost.ROLES, [1] * 5)},
        {"speeds": dict.fromkeys(cost.ROLES, [1] * 5 + [math.inf])},
    ],
)
def test_invalid_timing_inputs(kwargs):
    with pytest.raises(ValueError):
        cost.project(**kwargs)

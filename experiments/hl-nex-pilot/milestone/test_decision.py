import pytest
from decision import action, costs


@pytest.mark.parametrize(
    "low,high,expected",
    [
        (-0.2, -0.01, "diagnose_before_extending"),
        (-0.1, 0.0, "finish_both_unresolved"),
        (-0.1, 0.1, "finish_both_unresolved"),
        (0, 0.1, "finish_both_unresolved"),
        (0.01, 0.2, "finish_both_positive"),
    ],
)
def test_boundaries(low, high, expected):
    delta = (low + high) / 2
    x = dict(
        seed=42,
        precision="BF16",
        step=2000,
        windows=32,
        replicates=10000,
        scores=dict(
            macro=dict(low=4 + delta, full=4, low_minus_full=dict(delta=delta, ci95=[low, high]))
        ),
    )
    assert action(x) == expected
    x["step"] = 1750
    with pytest.raises(ValueError):
        action(x)


def test_budget():
    def rows(seconds):
        return [
            dict(
                step=i,
                total=i * 524288,
                sources={"en_cc": 524288},
                active_targets=500000,
                lr_L=0.001,
                padding=0,
                wall_seconds=seconds,
                validation=dict.fromkeys(["english", "chinese", "math", "qa"], 4.0),
            )
            for i in range(955, 959)
        ]

    summary = costs(rows(4), rows(3))
    assert summary["hl_cost_ratio"] == pytest.approx(4 / 3)
    assert summary["nearest_hl_to_low_endpoint"] == 957
    assert summary["relative_budget_difference"] == pytest.approx(0)

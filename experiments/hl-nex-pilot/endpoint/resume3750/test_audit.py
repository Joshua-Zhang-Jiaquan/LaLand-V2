"""Budget comparisons must use observed validations within the cap."""

from audit import capped


def test_cost_limit_excludes_a_better_and_closer_overrun():
    hl = [
        dict(step=1, ce=4, gpu_hours=1),
        dict(step=2, ce=5, gpu_hours=2),
        dict(step=3, ce=1, gpu_hours=3),
    ]
    control = dict(step=3, ce=2, gpu_hours=2.99)
    result = capped(dict(hl=hl, low=[control]))
    assert result["hl_best_within_budget"] == hl[0]
    assert result["hl_next"] == hl[2]
    assert result["low_minus_hl"] == -2


def test_exact_tie_counts_within_budget():
    hl = [dict(ce=2, gpu_hours=1), dict(ce=1, gpu_hours=3)]
    control = dict(ce=3, gpu_hours=1)
    result = capped(dict(hl=hl, low=[control]))
    assert result["hl_best_within_budget"] == hl[0]
    assert result["low_minus_hl"] == 1

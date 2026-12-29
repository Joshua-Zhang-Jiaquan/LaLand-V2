"""No clock-inferred step or unlabeled interim development comparisons."""

import pytest
from analysis_dev.trajectory import crossing, reading


@pytest.mark.parametrize("invalid", [0, -1, 513, True, 99.5, "100"])
def test_clock_rejects_nonsteps(invalid):
    with pytest.raises(ValueError):
        crossing(dict(cost_steps={"1.0": invalid}, pins=[invalid]))


def test_clock_requires_explicit_pin():
    assert crossing(dict(cost_steps={"1.0": 273}, pins=[128, 273, 512])) == 273
    with pytest.raises(ValueError):
        crossing(dict(cost_steps={"1.0": 273}, pins=[128, 512]))
    with pytest.raises(ValueError):
        crossing(dict(cost_steps={"1": 273}, pins=[273]))


def test_language_only_refreshes_do_not_report_zero_exact():
    r = dict(causal=5.14, metrics=dict(short=dict(nll=5.10)), retrieve=False)
    assert reading(r) == dict(long_nll=5.14, short_nll=5.10)

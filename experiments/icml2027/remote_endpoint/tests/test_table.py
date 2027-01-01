"""Synthetic checks. No need for a checkpoint, private archive or language data."""

from copy import deepcopy

import numpy as np
import pytest

from remote_effect import summarize
from remote_endpoint.table import render, verify


@pytest.fixture(scope="module")
def observed():
    grid = np.random.default_rng(24).uniform(1, 2, (40, 18, 256)).astype("f4")
    grid[:, 0] += .5
    grid[:, 11] += .3
    grid[:, 16] += .2
    grid[:, 17] = grid[:, 10]
    flags = np.zeros((40, 7, 8), dtype=bool)
    flags[:7, (0, 1, 2), 0] = True
    results = summarize(grid, flags)
    comparison = dict(reported_gpu_nll=float(grid[:, 4].mean(dtype=np.float64))-.001,
                      cpu_minus_gpu=.001, max_abs_per_history=.004)
    return results, comparison


def test_effects(observed):
    results, cmp = observed
    verify(results, cmp)
    text = render(dict(results=results, anchor_comparison=cmp))
    for s in ("Both native lower bounds exceeded", "matched exactly", "10,240",
              "Intact | 7 | 7 | 7 |", "ten reciprocal pairs", "265,984", "+0.0010000"):
        assert s in text


@pytest.mark.parametrize("path", [
    ["parents"], ["cluster_counts", "zh"], ["draws"],
    ["effects", "all", "live_feedback_length", "mean"],
    ["effects", "all", "live_full", "by_domain", "en"],
    ["effects", "later", "off_length", "mean"],
    ["effects", "first", "linear", "ci95", 0],
    ["routes", "original", "exchanged", "blocks"],
    ["routes", "donated", "buffer", "blocks"],
    ["zero_control", "blocks_with_changed_input"],
    ["native_both_positive"], ["linear_positive"],
])
def test_changed_evidence(observed, path):
    results, cmp = deepcopy(observed)
    x = results
    for part in path[:-1]:
        x = x[part]
    x[path[-1]] += 1
    with pytest.raises(ValueError):
        verify(results, cmp)


def test_negative_control(observed):
    results, cmp = deepcopy(observed)
    results["zero_control"].update(blocks_with_changed_input=1, exact=False)
    results.update(linear_interpretable=False, linear_positive=False)
    verify(results, cmp)
    assert "Linear attribution is unavailable" in render(dict(results=results, anchor_comparison=cmp))


def test_cross_device_drift(observed):
    results, cmp = observed
    for patch in ({"max_abs_per_history": .0001}, {"cpu_minus_gpu": -.001}):
        with pytest.raises(ValueError):
            verify(results, dict(cmp, **patch))

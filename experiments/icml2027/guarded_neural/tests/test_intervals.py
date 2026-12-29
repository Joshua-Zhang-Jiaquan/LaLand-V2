"""Synthetic stratified resampling and guard conditions, independent of the model."""

from copy import deepcopy
import pytest
import numpy as np

from guarded_neural import intervals, recheck


def records():
    rng = np.random.default_rng(6)
    rows = []

    def cell(cap):
        x = []
        for _ in range(2):
            value = float(rng.uniform(200, 260))
            original = value + float(rng.uniform(0.3, 0.7))
            # The full context lowers the same-cell absolute loss on average.
            if cap == "16384":
                value -= 10.0
                original -= 10.0
            x.append(
                dict(
                    active=[value, original, value - 0.1, value + 0.25],
                    inactive=1000.0,
                    top={k: dict(hits=6, wins=0, losses=0, changed=0) for k in intervals.ARMS},
                    max_dense_error=1e-6,
                )
            )
        return dict(results=x, reverts=dict(guarded=2, shuffle=0))

    for i in range(128):
        rows.append(dict(unit=i, **{cap: cell(cap) for cap in intervals.LENGTHS}))
    return rows


def test_independent_intervals():
    rows = records()
    result = intervals.summarize(rows)
    assert result["primary_passed"] and result["consider_generation"]
    assert result["lengths"]["4096"]["reverts"] == {"guarded": 256, "shuffle": 0}
    assert recheck.audit(rows, result) == 64
    result["lengths"]["16384"]["domains"]["english"]["all"]["guarded_minus"]["shuffle"][
        "interval95"
    ][0] += 0.1
    with pytest.raises(ValueError):
        recheck.audit(rows, result)


@pytest.mark.parametrize("issue", ["hits", "nll", "equality"])
def test_eligibility(issue):
    rows = records()
    if issue == "hits":
        rows[5]["4096"]["results"][0]["top"]["guarded"].update(hits=5, changed=1, losses=1)
    else:
        for r in rows:
            for item in r["4096" if issue == "nll" else "16384"]["results"]:
                if issue == "nll":
                    item["active"][2] += 1.0
                else:
                    item["active"][2] = item["active"][1]
    result = intervals.summarize(rows)
    assert result["primary_passed"] == (issue != "equality") and not result["consider_generation"]


@pytest.mark.parametrize(
    "key,value", [("max_dense_error", 1e-4), ("inactive", np.nan), ("inactive", -1)]
)
def test_bad_sums(key, value):
    rows = records()
    rows[2]["4096"]["results"][0][key] = value
    with pytest.raises(ValueError):
        intervals.captures(rows)


def test_identity():
    rows = records()
    rows[1] = deepcopy(rows[0])
    with pytest.raises(ValueError):
        intervals.captures(rows)

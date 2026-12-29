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


@pytest.mark.parametrize("before,delta", [(32, 2), (0, 2), (31, 3)])
def test_impossible_changes(before, delta):
    rows = records()
    top = rows[2]["16384"]["results"][0]["top"]
    for arm in top.values():
        arm["hits"] = before
    top["guarded"].update(wins=1, losses=1, changed=delta)
    with pytest.raises(ValueError, match="top counters"):
        intervals.captures(rows)


@pytest.mark.parametrize("field", ["primary_passed", "consider_generation", "hits"])
def test_decision_rechecked(field):
    rows = records()
    result = intervals.summarize(rows)
    if field == "hits":
        result["lengths"]["4096"]["top"]["guarded"]["hits"] += 1
    else:
        result[field] = not result[field]
    with pytest.raises(ValueError, match="drift"):
        recheck.audit(rows, result)


@pytest.mark.parametrize("arm", ["original", "shuffle", "neural"])
def test_roundoff_cannot_change_decision(arm):
    rows = records()
    for row in rows:
        for doc in row["16384"]["results"]:
            doc["active"] = [128.0, 130.0, 128.256, 130.0]
            if arm != "neural":
                doc["active"][0] = 128.256
                doc["active"][intervals.ARMS.index(arm)] = doc["active"][2]
    result = intervals.summarize(rows)
    metric = result["lengths"]["16384"]["overall"]["all"]["guarded_minus"][arm]
    boundary = metric["interval95"][1]
    if arm == "neural":
        # Direct differences and subtraction of means can fall on opposite
        # sides of this boundary even before the deliberate perturbation.
        assert (1128.256 - 1128.0) / 256 > 0.001
        adjusted = 0.001 - 1e-14
    else:
        assert boundary == 0
        adjusted = -1e-14
    metric["interval95"] = [adjusted, adjusted]
    with pytest.raises(ValueError, match="disputed threshold"):
        recheck.audit(rows, result)

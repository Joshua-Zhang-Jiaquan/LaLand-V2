"""Synthetic per-case evidence checks before averaging or receipt publication."""

import pytest

from evaluation import controls
from finalist_worker import evidence
from .fakes import parts


def workers(arm="ar"):
    return [
        dict(
            rank=i,
            seconds=1.0,
            hardware=dict(device="H100 synthetic", torch="x", cuda="y", precision="bf16", gpus=1),
            shard=dict(part=parts(arm, i)),
        )
        for i in range(8)
    ]


CONTROL = dict(family="linear", decoder="ar")


def test_opposing_errors_survive_control_averaging():
    data = workers()
    shards = [w["shard"]["part"] for w in data]
    for part in shards:
        for row in part["rows"]:
            for key in ("short", "long"):
                row[key].pop("background")  # Live AR controls have no background metric.
                row[key]["accuracy"] = 0.5
    evidence._distribution(data, CONTROL)
    reference = controls.aggregate(shards)["domains"]
    a, b = shards[0]["rows"][:2]
    for length in ("short", "long"):
        for key, delta in (("nll", 4.0), ("first", 5.0), ("accuracy", 1), ("first_accuracy", 1)):
            x, y = a[length], b[length]
            x[key] -= delta
            y[key] += delta
            assert controls.aggregate(shards)["domains"] == reference
            with pytest.raises(ValueError, match="per-document"):
                evidence._distribution(data, CONTROL)
            x[key] += delta
            y[key] -= delta


def test_live_metrics_and_trials_must_be_numeric():
    data = workers("loop")
    item = dict(family=None, decoder="diffusion")
    evidence._distribution(data, item)
    last = data[-1]["shard"]["part"]
    row = last["rows"][-1]["long"]
    trial = last["trials"][-1]
    for target, field, value, error in (
        (row, "first", float("inf"), "per-document"),
        (row, "accuracy", True, "per-document"),
        (row, "masked", float("nan"), "per-document"),
        (row, "background", -0.5, "per-document"),
        (trial, "nll", -0.1, "per-trial"),
        (trial, "first", False, "per-trial"),
        (trial, "exact", 0.5, "per-trial"),
    ):
        saved = target[field]
        target[field] = value
        with pytest.raises(ValueError, match=error):
            evidence._distribution(data, item)
        target[field] = saved
    row["head_off_nll"] = 1.0
    with pytest.raises(ValueError, match="per-document"):
        evidence._distribution(data, item)

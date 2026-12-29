"""Evidence integrity and paired accounting without importing model code."""

from copy import deepcopy
import pytest
from mass_replay import review as r


def check_time(data):
    return r.validate(data, r.read("stress.json")["torch"])


def test_every_measurement_is_paired_and_separate():
    report = r.review()
    assert (report["numerics"]["cases"], report["numerics"]["alarms"]) == (47, 23)
    panel = report["timing"]
    assert panel["standard"]["cases"] == 24
    assert panel["standard"]["calls"] == 1920
    assert panel["delayed"]["cases"] == panel["delayed"]["repairs"] == 4
    assert panel["frequent"]["repairs"] == 312
    assert panel["delayed"]["max_catchup_pages"] == 256
    assert panel["frequent"]["max_catchup_pages"] == 64


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r["cases"][0]["alarms"].__setitem__(2, True),
        lambda r: r["cases"][-1]["native"].update(mass_max_rel=10),
        lambda r: r["cases"][-1]["adaptive"].update(mass_max_rel=0),
        lambda r: r["counterexample"].update(adaptive=24),
    ],
)
def test_reject_modified_operator_measurement(mutation):
    data = r.read("stress.json")
    mutation(data)
    with pytest.raises(ValueError):
        r.numerical(data)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r.update(hardware_qualified=True),
        lambda r: r["cases"].pop(),
        lambda r: r["orders"].reverse(),
        lambda r: r["cases"][0]["checks"]["batch"]["ms"][1].__setitem__(2, float("inf")),
        lambda r: r["cases"][0]["checks"]["adaptive"]["ms"].pop(),
        lambda r: r["cases"][0]["checks"]["native"].update(gradient_max_l2=1),
        lambda r: r["cases"][-2]["work"].update(summary_input_pages=64),
        lambda r: r["cases"][-1]["work"].update(repairs=1),
    ],
)
def test_incomplete_timing_is_rejected(mutation):
    data = r.read("timing-a.json")
    mutation(data)
    with pytest.raises(ValueError):
        check_time(data)


def test_same_timing_or_different_resources():
    a = r.read("timing-a.json")
    with pytest.raises(ValueError, match="duplicate"):
        r.compare(a, deepcopy(a), a["torch"])
    b = r.read("timing-b.json")
    b["cases"][0]["checks"]["adaptive"]["non_io_saved_storage_bytes"] += 1
    with pytest.raises(ValueError, match="replay"):
        r.compare(a, b, a["torch"])

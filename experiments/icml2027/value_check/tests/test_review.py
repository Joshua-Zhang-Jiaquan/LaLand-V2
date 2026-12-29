"""Read only published aggregate evidence. Reject broken pairings."""

import pytest
from value_check import review as r


def test_signed_arithmetic_and_alarms():
    packet = r.read("stress.json")
    result = r.stress(packet)
    assert result["stress"]["cases"] == 47
    assert result["earlier"] == result["stress"]["alarms"] == 23
    summary = result["signed"]
    for kind, misses, fixed, always in (
        ("removed", 0, 36, 0),
        ("opposed", 0, 15, 0),
        ("retained", 10, 0, 36),
    ):
        counts = summary[kind]
        assert counts["errors"] == {"guard": misses, "mass": misses + fixed, "positive": always}
        assert counts["misses"] == misses
        assert counts["n"] == 72
    assert summary["opposed"]["selected_only"] == 56


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p["examples"].reverse(),
        lambda p: p["examples"].pop(),
        lambda p: p["examples"][0].update(sign=True),
        lambda p: p["examples"][4].update(denominator=0),
        lambda p: p["examples"][1]["values"].update(guard=float("nan")),
        lambda p: p["examples"][1]["values"].update(guard=25),
        lambda p: p["examples"][-1]["flags"].__setitem__(-1, True),
        lambda p: p["cases"][0]["seeds"].pop(),
        lambda p: p.update(approved=True),
        lambda p: p.update(design="0" * 64),
    ],
)
def test_cannot_silently_drop_hard_cases(mutate):
    data = r.read("stress.json")
    mutate(data)
    with pytest.raises(ValueError):
        r.stress(data)


def test_two_complete_runs():
    first = r.read("timing-a.json")
    second = r.read("timing-b.json")
    panel = r.compare(first, second, first["torch"])
    assert [row["calls"] for row in panel.values()] == [1920, 320, 320]
    assert sum(row["cases"] for row in panel.values()) == 32
    assert all(row["outside_tolerance"] == 0 for row in panel.values())
    with pytest.raises(ValueError, match="duplicate"):
        r.compare(first, first, first["torch"])


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p["cases"].reverse(),
        lambda p: p["orders"].pop(),
        lambda p: p["cases"][1]["checks"]["guarded"]["ms"].pop(),
        lambda p: p["cases"][1]["checks"]["guarded"]["ms"][0].__setitem__(2, 0),
        lambda p: p["cases"][1]["checks"]["adaptive"].update(state_l2=1),
        lambda p: p["cases"][-1]["work"]["guarded"].update(repairs=0),
        lambda p: p.update(threads=2),
        lambda p: p.update(hardware_qualified=True),
    ],
)
def test_reject_mismatched_runtime(mutate):
    data = r.read("timing-a.json")
    mutate(data)
    with pytest.raises(ValueError):
        r.validate(data, data["torch"])

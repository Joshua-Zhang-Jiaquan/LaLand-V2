"""Public checks do not require model or tensor imports."""

import pytest
from value_sample import review as r


def test_two_lengths_and_three_views():
    totals = r.verify(r.load())
    assert totals["packed"]["counts"]["queries"] == 5120
    assert totals["packed"]["counts"]["empty"] == 32
    for name in ("native", "protected"):
        assert totals[name]["counts"]["queries"] == 128
        assert totals[name]["counts"]["empty"] == 0


@pytest.mark.parametrize(
    "alter",
    [
        lambda x: x.update(documents=16),
        lambda x: x["source"].update(training=True),
        lambda x: x["results"].pop("4096"),
        lambda x: x["results"]["16384"]["routes"].update(suffix_queries=63),
        lambda x: x["results"]["4096"]["banks"].pop("native"),
    ],
)
def test_reject_changed_panel(alter):
    packet = r.load()
    alter(packet)
    with pytest.raises(ValueError):
        r.verify(packet)


@pytest.mark.parametrize(
    "alter",
    [
        lambda b: b["counts"].update(queries=512),
        lambda b: b["counts"].update(empty=0),
        lambda b: b["counts"].update(miss=999999),
        lambda b: b["counts"].update(union=-1),
        lambda b: b["counts"].update(nonpositive_miss=1),
        lambda b: b["counts"].update(stage_alarm=True),
        lambda b: b["errors"]["state_l2"].update(n=1),
        lambda b: b["errors"]["normalized_value"].update(p99=-1),
        lambda b: b["errors"]["numerator_per_mass"].update(p99=float("nan")),
        lambda b: b.update(peak_abs_value=float("inf")),
    ],
)
def test_reject_inconsistent_summary(alter):
    packet = r.load()
    alter(packet["results"]["16384"]["banks"]["packed"])
    with pytest.raises(ValueError):
        r.verify(packet)

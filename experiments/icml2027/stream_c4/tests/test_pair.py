import numpy as np
import pytest
from stream_c4.optimizer_pair import summarize, time_check, telemetry


def test_throughput_and_interaction():
    t = np.repeat(
        np.array([[10.0, 9.0, 8.0, 6.0], [12.0, 11.0, 10.0, 8.0]])[:, :, None], 100, 2
    )
    r = summarize(t)
    z = r["modes"]["both"]
    assert z["ratio"] == 11 / 7 and z["positions_per_second"] == 1048576 / 7
    assert z["saved"]["ci95"] == [4.0, 4.0] and z["saved"]["consistent_positive"]
    assert r["more_than_additive"]["seconds_per_update"] == 1.0
    t[1, 3] = 13.0
    u = summarize(t)["modes"]["both"]
    assert u["saved"]["ci95"] == [1.5, 1.5] and not u["saved"]["consistent_positive"]


def test_shared_block_indices_preserve_easy_and_hard_batches():
    # The same ten easy and ten hard batches are present in both orders.
    t = np.tile(np.repeat(np.arange(1.0, 11.0), 10), (2, 4, 1))
    t[:, 1] -= 0.5
    out = summarize(t)
    assert out["modes"]["cast"]["saved"]["ci95"] == [0.5, 0.5]
    t[:, 2, :10] += 50
    assert summarize(t)["modes"]["retain"]["saved"]["ci95"][1] == 0.0
    for data in (t[:, :, :99], t * 0, t * np.nan):
        with pytest.raises(ValueError):
            summarize(data)


def test_sensor_intervals_and_max_rank():
    t = np.array([[1.0 + i / 10, 3.0] for i in range(8)])
    time_check(t, 2.0)
    with pytest.raises(ValueError):
        time_check(t, 1.65)
    spans = t + np.arange(100)[:, None, None] * 5
    cards = [str(i) for i in range(8)]
    data = []
    for k in range(100):
        for c in cards:
            data.extend([(5 * k + 2, c, 0.5, 200, 10), (5 * k + 3, c, 1.0, 300, 11)])
    out = telemetry(spans, cards, data)
    assert out["samples"] == 800 and out["busy_fraction"] == 0.5
    assert out["power_watts"] == 200 and out["used_gib"] == 10
    for changed in (data[1:], data + [data[-1]], [(1, "x", 1, 100, 1)] + data):
        with pytest.raises(ValueError):
            telemetry(spans, cards, changed)


def test_disjoint_but_correct_duration_is_not_a_collective():
    disjoint = np.tile(np.array([[1.0, 3.0]]), (8, 1))
    disjoint[-1] = [3.0, 5.0]
    with pytest.raises(ValueError, match="maximum"):
        time_check(disjoint, 2.0)


def test_unbalanced_collection_is_visible_separately():
    spans = (
        np.tile(np.array([[1.0, 3.0]]), (100, 8, 1)) + 5 * np.arange(100)[:, None, None]
    )
    cards = [str(i) for i in range(8)]
    rows = []
    for j in range(100):
        rows.extend((5 * j + 1.1 + i / 10, "0", 1.0, 700.0, 20.0) for i in range(7))
        rows.extend((5 * j + 1.9, c, 0.0, 100.0, 8.0) for c in cards[1:])
    v = telemetry(spans, cards, rows)
    assert v["busy_fraction"] == 0.5
    assert v["equal_cards_and_updates"]["busy_fraction"] == 0.125
    assert v["duration_weighted_equal_cards"]["busy_fraction"] == 0.125
    assert v["samples_per_card"] == [700] + 7 * [100]

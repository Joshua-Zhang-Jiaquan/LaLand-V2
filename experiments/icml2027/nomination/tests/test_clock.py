from copy import deepcopy
import math

import pytest

from nomination import clock


def history(preparation=0., scale=1.):
    rows, h = [], 0.
    for j in range(1, 513):
        h += scale * (.003 + .03 * (j % 128 == 0) + .02 * (j % 128 == 1))
        if j in (128, 289, 512):
            h += .04
        rows.append(dict(step=j, stage=0, batch=32, width=16384, hours=h, seconds=1.35 * scale,
                         tokens=j * 524288, dev=3 + .05*j))
    source = dict(qualified=True, step=512, teacher_hours=preparation,
                  teacher="teacher" if preparation else None, hours=h, exit_hours=h+.02)
    return source, rows


def test_clock_prices_all_nonstandard_events_once():
    snapshot, rows = history(.3)
    r = clock.rate(snapshot, rows)
    assert r["ordinary"] == pytest.approx(.003)
    assert r["final"] == pytest.approx(.07)
    assert r["evaluation"] == pytest.approx(.03)
    assert r["save"] == pytest.approx(.02)
    assert r["preparation"] == .3
    h = snapshot["exit_hours"] + .3
    assert clock.forecast(r, 513) == pytest.approx(h+.003)
    assert clock.forecast(r, 640) == pytest.approx(h+.384+.03)
    assert clock.forecast(r, 641) == pytest.approx(h+.387+.03+.02)
    assert clock.forecast(r, 2048) == pytest.approx(h+1536*.003+11*(.03+.02)+.07)


def test_clocks_ignore_outcome_and_short_spikes():
    a, rows = history()
    old = clock.rate(a, rows)
    for row in rows:
        row["dev"] *= -10
        row["answer"] = float("nan")
    assert old == clock.rate(a, rows)
    b, later = history()
    for row in later[300:]:
        row["hours"] += .5
    b["hours"] += .5
    b["exit_hours"] += .5
    new = clock.rate(b, later)
    assert old["ordinary"] == pytest.approx(new["ordinary"])
    assert new["start"] == pytest.approx(old["start"] + .5)


@pytest.mark.parametrize("mutation", ["missing", "hours", "teacher", "tokens", "stage", "qualified",
                                       "invalid_cost", "seconds", "overlap", "invalid_teacher"])
def test_refuse_noisy_records(mutation):
    a, rows = history()
    if mutation == "missing":
        rows.pop()
    if mutation == "hours":
        rows[-1]["hours"] -= .001
    if mutation == "teacher":
        a["teacher"] = "missing"
    if mutation == "tokens":
        rows[2]["tokens"] += 1
    if mutation == "stage":
        rows[9]["stage"] = 1
    if mutation == "qualified":
        a["qualified"] = False
    if mutation == "invalid_cost":
        a["exit_hours"] = float("inf")
    if mutation == "seconds":
        for row in rows:
            row["seconds"] = 20
    if mutation == "overlap":
        rows[41]["hours"] = rows[40]["hours"]
    if mutation == "invalid_teacher":
        a["teacher_hours"] = float("nan")
    with pytest.raises(ValueError):
        clock.rate(a, rows)


def test_grid_selection_is_reproducible_and_teacher_is_priced():
    rates = {name: clock.rate(*history(t)) for name,t in (("base",0.), ("expensive",.4))}
    q = clock.target(rates)
    assert q == clock.target(dict(reversed(list(rates.items()))))
    assert q["estimate_only"] and q["tolerance"] == .02
    assert q["target_hours"] > max(x["start"] for x in rates.values())
    assert math.isclose(q["upper_hours"], q["target_hours"] * 1.02)
    assert 0 < q["seconds_in_window"] < 80
    assert q["projections"]["base"]["step"] > q["projections"]["expensive"]["step"]
    for name, arm in q["projections"].items():
        assert arm["cost"] >= q["target_hours"]
        assert arm["step"] % 128 == 0 and arm["projected_match"]


def test_projection_can_require_manual_pauses():
    r = clock.rate(*history())
    other = dict(r, start=r["start"]+.21, preparation=.21)
    q = clock.target({"a":r,"b":other})
    assert [a["projected_match"] for a in q["projections"].values()].count(False) == 1


def test_refuse_impossible_horizons_and_poor_shapes():
    r = clock.rate(*history())
    for config in ({}, {"a":r}, {i:r for i in range(5)},
                   {"a":r,"b":dict(r,start=20.)}, {"a":r,"b":dict(r,ordinary=-1)},
                   {"a":r,"b":dict(r,save=float("nan"))}):
        with pytest.raises(ValueError):
            clock.target(deepcopy(config))
    for step in (512, True, 2049, 678.):
        with pytest.raises(ValueError):
            clock.forecast(r, step)

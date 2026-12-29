import pytest
from finalist_dev import clocks
from .fakes import logs


def test_cost_trace_earliest_target_and_teacher():
    x = clocks.compact(*logs(pauses=(995, 1001, 1005)))
    t = clocks.choose(x, target=10.0, tolerance=0.02)
    assert t["published"]["step"] == 1001 and t["grid"]["step"] == 1024
    a = clocks.choose(x, target=10.0, tolerance=0.02, teacher_hours=0.05)
    assert a["published"]["step"] == 995
    assert a["published"]["within_target"]
    assert not clocks.choose(x, target=20.49, tolerance=0.02)["eligible"]
    with pytest.raises(ValueError, match="already"):
        clocks.choose(x, target=1.0, tolerance=0.02)
    with pytest.raises(ValueError, match="window"):
        clocks.choose(x, target=10.0, tolerance=0.021)


def test_boundary_inclusive_and_no_earlier_point():
    x = clocks.compact(*logs(pauses=(1020,)))
    assert clocks.choose(x, target=10.0, tolerance=0.02)["eligible"]
    early = clocks.compact(*logs(stop=999, pauses=(999,)))
    assert not clocks.choose(early, target=10.0, tolerance=0.02)["eligible"]


@pytest.mark.parametrize("problem", ["exit", "duplicate", "clock", "skip", "grid", "receipt"])
def test_bad_timelines(problem):
    rows, events = logs()
    if problem == "exit":
        events.pop()
    if problem == "duplicate":
        events.insert(0, events[0])
    if problem == "clock":
        rows[1027]["hours"] += 0.001
    if problem == "skip":
        rows.pop(1023)
    if problem == "grid":
        events = [r for r in events if not (r["step"] == 1024 and r["event"] == "checkpoint")]
    if problem == "receipt":
        events[-1]["attempt"] = "mismatch"
    with pytest.raises(ValueError):
        clocks.compact(rows, events)


def test_forecast_has_no_posthoc_selection():
    screens = {"a": dict(step=512, hours=5.12, exit_hours=5.125, teacher_hours=0.0, qualified=True)}
    p = clocks.forecast(screens, target=10.0)
    assert p["runs"]["a"]["grid_step"] == 1024
    assert not p["runs"]["a"]["predicted_grid_match"]
    assert p["runs"]["a"]["predicted_step_window"] == pytest.approx(20)


def test_verified_logs_and_live_estimate():
    import json, hashlib
    from finalist_dev import records

    pack = lambda rows: b"".join(json.dumps(r).encode() + b"\n" for r in rows)
    sha = lambda b: hashlib.sha256(b).hexdigest()
    rows, events = logs()
    x, y = pack(rows), pack(events)
    clock = records.timeline(x, y, expected_training=sha(x), expected_costs=sha(y))
    assert clock == clocks.compact(rows, events)
    live = pack(rows[:992])
    a = records.progress(
        live, expected_training=sha(live), screen=dict(hours=5.12, teacher_hours=0.0), target=10.0
    )
    assert a["estimate_only"] and a["estimated_updates_to_lower"] == pytest.approx(8.0)
    with pytest.raises(ValueError):
        records.timeline(x[:-1], y, expected_training=sha(x), expected_costs=sha(y))
    with pytest.raises(ValueError):
        records._json(b'{"key":1,"key":2}')

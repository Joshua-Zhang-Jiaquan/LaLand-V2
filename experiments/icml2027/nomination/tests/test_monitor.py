import json
import pytest

from evaluation.long_context import digest
from finalist_dev import clocks
from nomination import monitor
from nomination.tests.test_clock import history


def inputs(n=0):
    p, rows = history(.3)
    s, _ = history()
    p["rounds"],s["rounds"] = 2,1
    screens = {str(i): {} for i in range(36)}
    screens.update(loop=p,single=s)
    target = p["hours"]+.3+.301
    lock = dict(clock=clocks.VERSION, screens=screens, finalists=["single","loop"],
                tolerance=.02, target_hours=target)
    for j in range(1,n+1):
        rows.append(dict(step=512+j, tokens=(512+j)*524288,hours=p["hours"]+.003*j))
    training = b"".join((json.dumps(x)+"\n").encode() for x in rows)
    return lock, digest(lock), "loop", training


def test_progress_forecasts_only():
    for n, state in ((0,"between_regular_saves"),(102,"inside_window_check_publications"),
                     (123,"inspect_publication_history")):
        note = monitor.progress(*inputs(n))
        assert not note["evidence"] and note["estimate_only"]
        assert note["charges_teacher_once"] and note["status"] == state
        assert note["remaining_seconds_to_lower"] == pytest.approx((.301-.003*n)*450)
    a,_,name,raw = inputs()
    a["target_hours"] += .08
    assert monitor.progress(a,digest(a),name,raw)["status"] == "grid_may_intersect"


def test_observation_failures():
    a,key,k,raw = inputs()
    for tag, name, log in ((key,k,raw[:-1]),(key,"x",raw),(digest("x"),k,raw)):
        with pytest.raises(ValueError):
            monitor.progress(a,tag,name,log)
    a["screens"]["loop"]["rounds"] = 1
    with pytest.raises(ValueError):
        monitor.progress(a,digest(a),k,raw)


def test_retention_only_grows_and_includes_latest_pause():
    pins = monitor.retention(None, [17,512,2000])
    assert len(pins)==15 and set(range(512,2049,128)) <= set(pins)
    new = monitor.retention(1341, pins)
    assert set(new) == {1341,*pins}
    assert new == monitor.retention(1341, new)
    for s,prev in ((1,[]), (2000,[0]),(None,["17"]), (None,[True]),(None,{})):
        with pytest.raises(ValueError):
            monitor.retention(s,prev)

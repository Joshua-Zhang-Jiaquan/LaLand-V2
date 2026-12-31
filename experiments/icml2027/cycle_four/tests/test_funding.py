"""Local synthetic data only. No API calls."""

from pathlib import Path
import runpy

import pytest

from cycle_four import campaign as c
from ops import controller as ops

scripts = Path(__file__).resolve().parents[4] / "scripts"
recover = runpy.run_path(str(scripts / "icml2027-cycle-four-recover.py"))
fund = recover["fund"]
ids = list("abcd")


def history():
    return dict(
        total=4,
        events=[
            dict(
                reason="JobStopping",
                message=fund["CAUSE"],
                object_type="job",
                object_id=jid,
                first_timestamp="1798709295000",
                last_timestamp="1798709295000",
            )
            for jid in ids
        ],
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("object_type", "pod"),
        ("object_id", "c"),
        ("message", "manual"),
        ("last_timestamp", "1798709295001"),
        ("reason", "JobStopped"),
    ],
)
def test_unambiguous_budget_history(field, value):
    page = history()
    fund["verify_events"](ids, page)
    page["events"][0][field] = value
    with pytest.raises(ValueError):
        fund["verify_events"](ids, page)


def test_incomplete_pages():
    page = history()
    page["total"] = 5
    with pytest.raises(ValueError):
        fund["verify_events"](ids, page)


def test_wave_capacity():
    state = dict(charged_and_reserved=dict(screen=423), committed=0)
    fund["room"](state, 4, "screen", 480)
    state["committed"] = 1
    with pytest.raises(ValueError):
        fund["room"](state, 4, "screen", 480)
    state["committed"] = 0
    state["charged_and_reserved"]["screen"] = 645
    with pytest.raises(ValueError):
        fund["room"](state, 4, "screen", 480)


def test_approved_scope_only(monkeypatch):
    import hashlib

    project = "example"
    pin = hashlib.sha256(project.encode()).hexdigest()
    monkeypatch.setitem(fund["project_pin"].__globals__, "ALTERNATIVE", pin)
    monkeypatch.setitem(fund, "ALTERNATIVE", pin)
    template = dict(
        project_id=ops.PROJECT,
        task_priority="4",
        logic_compute_group_id=ops.GROUP,
        framework_config=[dict(instance_count=1)],
    )
    fund["shape"](template)
    cfg = c.design("H2", 10882)
    spec = recover["operator"].spec_for(cfg, 480)
    req = recover["request"](template, project, spec, "test")
    assert template["project_id"] == ops.PROJECT and req["project_id"] == project
    assert req["name"].endswith("h2-s42-005")
    assert int(req["max_running_time_ms"]) == 480 * 60000
    for change in (
        dict(project_id="other"),
        dict(logic_compute_group_id="other"),
        dict(task_priority=5),
        dict(framework_config=[dict(instance_count=2)]),
        dict(name=req["name"][:-1] + "4"),
        dict(name=req["name"].replace("s42", "s43")),
    ):
        with pytest.raises(ValueError):
            fund["shape"]({**req, **change})


@pytest.mark.parametrize(
    "member,balance", [(False, "1"), (True, "0"), (True, "NaN"), (True, "-0.49")]
)
def test_unfunded_or_nonmember_rejected(monkeypatch, member, balance):
    fn = fund["funding"]
    monkeypatch.setitem(fn.__globals__, "project_pin", lambda _: True)
    monkeypatch.setitem(
        fn.__globals__,
        "project_row",
        lambda *_: dict(
            is_member=member,
            priority_name=4,
            member_remain_budget=balance,
            remain_budget="2000",
        ),
    )
    with pytest.raises(ValueError):
        fn({"workspace_id": "synthetic"}, "example")

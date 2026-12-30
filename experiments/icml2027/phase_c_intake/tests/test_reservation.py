"""Exercise the real Phase C admission callbacks using a memory-only scheduler."""

import pytest

from dispatch_guard import admission as guard
from ops import controller as ops
from phase_c_intake import operator
from .fakes import setup, preview, save


def account(z):
    with guard.installed(z.private, persist=False):
        return operator.account(z.private, z.template, z.pilot)


def peer(name, job="peer", count=8):
    return dict(
        job_id=job,
        project_id=ops.PROJECT,
        logic_compute_group_id=ops.GROUP,
        name=name,
        gpu_count=count,
        status="job_restarting",
    )


def omitted_then_replaced(z):
    first = peer("unrelated", job="earlier")
    z.jobs["earlier"] = first
    pending = peer("new", job="arrived", count=24)
    pages = [[first], [pending]]
    base = ops.q

    def query(op, args):
        if op == "ListJobs":
            page = pages.pop(0)
            return {"jobs": page, "total": len(page)}
        return base(op, args)

    return query, pages


def test_second_inventory_before_pin(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    key = preview(z)
    query, pages = omitted_then_replaced(z)
    monkeypatch.setattr(ops, "q", query)
    with pytest.raises(ValueError, match="commitment limit"):
        operator.execute(**z.kw, operation=key, dispatch=True)
    assert not pages
    assert "CreateJob" not in z.calls
    assert not (z.run / "pins.json").exists()
    assert not (z.locks / "active.json").exists()


def test_active_pilot_uses_greater_of_limit_and_actual(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    existing = account(z)["charged_and_reserved"]["diagnose"]
    save(z.pilot / "receipt-002.json", dict(Result=dict(job_id="pilot")))
    job = z.jobs["pilot"] = dict(
        peer("pilot", job="pilot"), running_time_ms=300000, max_running_time_ms="3600000"
    )
    for amount, expected in ((300000, 8), (5400000, 12)):
        job["running_time_ms"] = amount
        snap = account(z)
        assert snap["committed"] == 8
        assert snap["charged_and_reserved"]["diagnose"] == pytest.approx(existing + expected)
    job["status"] = "job_succeeded"
    job["running_time_ms"] = 900000
    assert account(z)["charged_and_reserved"]["diagnose"] == pytest.approx(existing + 2)


def test_no_silent_pilot_discount(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    save(z.pilot / "receipt-002.json", dict(Result=dict(job_id="pilot")))
    job = z.jobs["pilot"] = dict(peer("pilot", job="pilot"), running_time_ms=12)
    with pytest.raises(ValueError, match="reservation"):
        account(z)
    job.update(max_running_time_ms=1200, gpu_count=4)
    with pytest.raises(ValueError, match="unaccounted"):
        account(z)
    job.update(gpu_count=8, status="job_succeeded", running_time_ms=0)
    with pytest.raises(ValueError, match="successful charge"):
        account(z)


def test_untracked_other_campaign_job(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    for key in ("s16-linear-s42-999", "score-finalists-abc-002"):
        j = peer("laland-v2-ic27-" + key)
        z.peers = [j]
        with pytest.raises(ValueError, match="untracked"):
            account(z)
        z.jobs["peer"] = j
        z.peers = []
        save(z.private / "observed-commitments.json", {"peer": 8})
        with pytest.raises(ValueError, match="untracked"):
            account(z)
    z.jobs["peer"] = peer("another-in-scope")
    assert account(z)["committed"] == 8


@pytest.mark.parametrize("mode", ["phase", "duration", "spec", "missing", "alias", "shape", "gap"])
def test_unrelated_history_required(tmp_path, monkeypatch, mode):
    z = setup(tmp_path, monkeypatch)
    work = z.ledger / "001"
    if mode == "gap":
        work.rename(z.ledger / "002")
    elif mode == "missing":
        (work / "request.json").unlink()
    else:
        key = {
            "phase": "manifest",
            "spec": "spec",
            "duration": "request",
            "shape": "request",
            "alias": "receipt",
        }[mode]
        path = work / (key + ".json")
        item = ops.read(path)
        if mode == "phase":
            item["phase"] = "evaluate"
        if mode == "duration":
            item["max_running_time_ms"] = "15"
        if mode == "spec":
            item["seed"] = 43
        if mode == "alias":
            item["job_id"] = "reference"
        if mode == "shape":
            item["framework_config"] *= 2
        save(path, item)
    with pytest.raises(ValueError):
        account(z)
    assert "CreateJob" not in z.calls

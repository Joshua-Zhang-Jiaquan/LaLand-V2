"""A peer may be visible by scheduler ID before the matching ledger exists."""

import pytest

from dispatch_guard import admission as guard
from ops import controller as c

ARM = "s10-write-s42"
SPEC = dict(id=ARM, phase="screen", minutes=75)


def job(status, name=None):
    return dict(
        job_id="held",
        name=name or f"laland-v2-ic27-{ARM}-003",
        status=status,
        gpu_count=8,
        project_id=c.PROJECT,
        logic_compute_group_id=c.GROUP,
    )


@pytest.mark.parametrize("status", guard.ACTIVE)
def test_missing_ledger_duplicate(tmp_path, monkeypatch, status):
    original = c.eligible

    def listing(req, active_only=True):
        return {"held": job(status)} if active_only else {}

    monkeypatch.setattr(c, "list_mine", listing)
    with guard.installed(tmp_path, persist=False):
        snapshot = c.account(tmp_path, {}, tmp_path)
        assert snapshot["committed"] == 8 and snapshot["states"] == {}
        # Before the fix this was accepted even with a competing live attempt.
        original(snapshot, SPEC)
        c.list_mine({}, False)
        with pytest.raises(ValueError, match="same experiment"):
            c.eligible(snapshot, SPEC)
        c.eligible(snapshot, dict(SPEC, id="s11-gated-s42"))
        c.eligible(snapshot, dict(SPEC, id="s10-write"))
    assert c.eligible is original
    assert not (tmp_path / "observed-commitments.json").exists()


def test_prior_omission_then_release(tmp_path, monkeypatch):
    c.save(tmp_path / "observed-commitments.json", {"held": 8})
    reply = job("job_restarting")
    monkeypatch.setattr(c, "list_mine", lambda *a, **kw: {})
    monkeypatch.setattr(c, "q", lambda *a, **kw: reply)
    with guard.installed(tmp_path):
        first = c.account(tmp_path, {}, tmp_path)
        with pytest.raises(ValueError, match="same experiment"):
            c.eligible(first, SPEC)
        reply = {"job_id": "held", "status": "job_succeeded"}
        second = c.account(tmp_path, {}, tmp_path)
        assert second["committed"] == 0
        c.eligible(second, SPEC)


def test_no_reuse_after_inventory_failure(tmp_path, monkeypatch):
    snapshots = iter([{}, {"held": job("job_running")}])
    monkeypatch.setattr(c, "list_mine", lambda *a, **kw: next(snapshots))
    original = c.eligible
    with pytest.raises(ValueError, match="missing guarded"):
        with guard.installed(tmp_path):
            view = c.account(tmp_path, {}, tmp_path)
            c.eligible(view, SPEC)
            with pytest.raises(StopIteration):
                c.account(tmp_path, {}, tmp_path)
                c.account(tmp_path, {}, tmp_path)
            c.eligible(view, SPEC)
    assert c.eligible is original

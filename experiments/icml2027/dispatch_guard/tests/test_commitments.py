import pytest

from ops import controller as c
from dispatch_guard import admission as guard


def remember(private, jobs):
    guard.reconcile_commitments(private, jobs, persist=True)


def job(n="peer", status="job_restarting", count=8):
    return dict(
        job_id=n,
        name="shared",
        project_id="peer",
        logic_compute_group_id=c.GROUP,
        status=status,
        gpu_count=count,
    )


def test_filter_and_omitted_peer(tmp_path, monkeypatch):
    def scheduler(op, params):
        if op == "ListJobs":
            assert "job_restarting" in params["status_list"]
            return dict(jobs=[job()], total=1)
        assert op == "GetJob" and params == dict(job_id="peer")
        return job()

    monkeypatch.setattr(c, "q", scheduler)
    first = guard.account(tmp_path, dict(workspace_id="example"), tmp_path)
    assert first["other_group_commitments"] == 8 and first["available"] == 24
    monkeypatch.setattr(c, "list_mine", lambda _, **kw: {})
    second = guard.account(tmp_path, {}, tmp_path)
    assert first == second


def test_restarting_at_limit(tmp_path, monkeypatch):
    jobs = {
        str(i): job(str(i), s)
        for i, s in enumerate(["job_running", "job_queuing", "job_starting", "job_restarting"])
    }
    monkeypatch.setattr(c, "list_mine", lambda _, **kw: jobs.copy())
    result = guard.account(tmp_path, {}, tmp_path)
    assert result["committed"] == 32 and result["available"] == 0
    with pytest.raises(ValueError):
        c.eligible(result, dict(id="diag-a128", phase="diagnose", minutes=15))


@pytest.mark.parametrize("status", c.TERMINAL)
def test_terminal_liberates_cards_once(tmp_path, monkeypatch, status):
    remember(tmp_path, {"peer": job()})
    monkeypatch.setattr(c, "q", lambda *_: job(status=status))
    current = {}
    remember(tmp_path, current)
    assert not c.committed(current["peer"])
    monkeypatch.setattr(c, "q", lambda *_: pytest.fail("repeated terminal lookup"))
    remember(tmp_path, {})


@pytest.mark.parametrize("bad", [job("different"), job(status="unknown"), job(count=4)])
def test_changed_receipt_blocks_release(tmp_path, monkeypatch, bad):
    remember(tmp_path, {"peer": job()})
    monkeypatch.setattr(c, "q", lambda *_: bad)
    with pytest.raises(ValueError):
        remember(tmp_path, {})
    assert c.read(tmp_path / "observed-commitments.json") == {"peer": 8}


def test_lookup_failure_preserves_inventory(tmp_path, monkeypatch):
    remember(tmp_path, {"peer": job()})

    def error(*_):
        raise TimeoutError

    monkeypatch.setattr(c, "q", error)
    with pytest.raises(TimeoutError):
        remember(tmp_path, {})
    assert c.read(tmp_path / "observed-commitments.json") == {"peer": 8}


def test_unsafe_inventory_and_counts(tmp_path):
    with pytest.raises(ValueError):
        remember(tmp_path, {"peer": job(count=0)})
    path = tmp_path / "observed-commitments.json"
    c.save(path, {"peer": False})
    with pytest.raises(ValueError):
        remember(tmp_path, {})
    path.unlink()
    path.symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError):
        remember(tmp_path, {})


def test_read_only_reconciliation(tmp_path):
    first = {"peer": job()}
    guard.reconcile_commitments(tmp_path, first)
    assert not list(tmp_path.iterdir())
    remember(tmp_path, first)
    restored = {}
    guard.reconcile_commitments(tmp_path, restored, lookup=lambda *_: job())
    assert restored == first
    guard.reconcile_commitments(tmp_path, {}, lookup=lambda *_: job(status="job_succeeded"))
    assert c.read(tmp_path / "observed-commitments.json") == {"peer": 8}


def test_restoration_and_same_filter(tmp_path):
    original = c.list_mine, c.ACTIVE
    with pytest.raises(ZeroDivisionError):
        with guard.installed(tmp_path):
            assert c.committed(job()) and guard.committed(job())
            for state in guard.ACTIVE + c.TERMINAL:
                for count in [1, 8]:
                    j = job(status=state, count=count)
                    assert guard.committed(j) == c.committed(j)
            with pytest.raises(ValueError):
                with guard.installed(tmp_path):
                    pytest.fail("nested guard allowed")
            raise ZeroDivisionError
    assert original == (c.list_mine, c.ACTIVE)


@pytest.mark.parametrize("target", ["context", "ops", "confirmation"])
def test_cli_guard(tmp_path, monkeypatch, target):
    import sys
    from dispatch_guard import __main__ as cli
    from context_ops import __main__ as ctx
    from confirmation_ops import __main__ as pair

    original = ["scheduler", target, "--private", str(tmp_path), "--pilot", "example"]
    monkeypatch.setattr(sys, "argv", original)
    observed = []

    def main():
        assert sys.argv == [original[0], *original[2:]]
        assert c.committed(job())
        observed.append(target)

    monkeypatch.setattr(dict(context=ctx, ops=c, confirmation=pair)[target], "main", main)
    cli.main()
    assert sys.argv is original and observed == [target]


def test_cli_rejects_ambiguous_path(tmp_path, monkeypatch):
    import sys
    from dispatch_guard import __main__ as cli

    monkeypatch.setattr(sys, "argv", ["dispatch", "ops", "--private", str(tmp_path), "--private=x"])
    with pytest.raises(SystemExit):
        cli.main()

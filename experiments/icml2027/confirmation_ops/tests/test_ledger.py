import hashlib
from pathlib import Path
import shlex

import pytest

from confirmation_ops import ledger, mission, worker
from confirmation_ops.__main__ import parser
from long_training import contract as c
from ops import controller as ops

H, B = c.digest("test"), c.digest("blob")
NAME = "c21-local-s42"


def mock_setup(root, monkeypatch):
    private, pilot = root / "private", root / "pilot"
    pilot.mkdir()
    (root / "hl-next16").mkdir()
    (root / "hl-next16/hold").touch()
    (private / "results").mkdir(parents=True)
    source = private / "release" / H
    source.mkdir(parents=True)
    monkeypatch.setattr(ledger, "release", lambda *a, **kw: (source, B))
    monkeypatch.setattr(ops, "REPO", source)
    snapshot = dict(committed=24, states={}, charged_and_reserved={k: 0.0 for k in ops.PHASE_HOURS})
    monkeypatch.setattr(ledger, "account", lambda *a, **kw: snapshot)
    template = dict(
        project_id=ops.PROJECT,
        logic_compute_group_id=ops.GROUP,
        workspace_id="x",
        task_priority="4",
        framework="pytorch",
        framework_config=[
            dict(instance_count=1, instance_spec_price_info=dict(gpu_info=dict(gpu_type="H100")))
        ],
    )
    return private, pilot, template


def fake_response(monkeypatch):
    seen = []

    def q(method, data):
        if method == "CreateJob":
            assert not seen
            seen.append(ops.read(data))
            return {"job_id": "simulated"}
        assert method == "GetJob" and data == {"job_id": "simulated"}
        return dict(
            **seen[-1], job_id="simulated", gpu_count=8, status="job_queuing", priority_name=4
        )

    monkeypatch.setattr(ops, "q", q)
    return seen


def test_costed_smoke_submission_replay_and_lock(tmp_path, monkeypatch):
    private, pilot, t = mock_setup(tmp_path, monkeypatch)
    seen = fake_response(monkeypatch)
    result = ledger.submit(private, pilot, t, H, dispatch=True)
    work = private / "ledger" / result["run"] / "001"
    req = seen[0]
    assert req["max_running_time_ms"] == "1800000" and req["name"].startswith("laland-v2-")
    line = shlex.split(req["command"])
    assert len(line) == 6 and line[0] == "bash" and line[2] == str(work)
    args, s = worker.verify(work, private, pilot, line[-1])
    assert s == mission.smoke(B) and args == mission.smoke_command(private, B)
    assert (work / "receipt.json").is_file()
    with pytest.raises(ValueError, match="already attempted"):
        ledger.submit(private, pilot, t, H, dispatch=True)
    with pytest.raises(ValueError, match="changed attempt"):
        worker.verify(work, private, pilot, B)
    (work / "spec.json").write_text("{}")
    with pytest.raises((ValueError, KeyError)):
        worker.verify(work, private, pilot, line[-1])
    assert len(seen) == 1


def test_ambiguous_creation_is_not_retried(tmp_path, monkeypatch):
    private, pilot, t = mock_setup(tmp_path, monkeypatch)
    count = []

    def fail(method, args):
        count.append(method)
        raise TimeoutError

    monkeypatch.setattr(ops, "q", fail)
    with pytest.raises(TimeoutError):
        ledger.submit(private, pilot, t, H, dispatch=True)
    work = private / "ledger" / mission.smoke_id(B) / "001"
    assert (work / "request.json").is_file() and not (work / "receipt.json").exists()
    with pytest.raises(ValueError):
        ledger.submit(private, pilot, t, H, dispatch=True)
    assert count == ["CreateJob"]


def test_git_tree_rejects_missing_and_changed(tmp_path, monkeypatch):
    key = "experiments/icml2027/x/a.py"
    target = tmp_path / key
    target.parent.mkdir(parents=True)
    target.write_bytes(b"abc")
    entries = {key: ops.digest(target)}
    oid = hashlib.sha256(b"blob 3" + bytes(1) + b"abc").hexdigest()
    monkeypatch.setattr(
        ops, "git", lambda *a: "sha256" if a[0] == "rev-parse" else f"100644 blob {oid}\t{key}"
    )
    ledger.verify_tree(tmp_path, H, entries)
    with pytest.raises(ValueError):
        ledger.verify_tree(tmp_path, H, {})
    target.write_bytes(b"new")
    with pytest.raises(ValueError):
        ledger.verify_tree(tmp_path, H, {key: ops.digest(target)})


def test_training_and_observer_share_chronology(tmp_path):
    for i, name in enumerate([NAME, "dev131-" + NAME], 1):
        home = tmp_path / "ledger" / name / "001"
        home.mkdir(parents=True)
        ops.save(home / "spec.json", dict(id=name, operation=H))
        ops.save(
            home / "manifest.json",
            dict(name=name + "/001", sequence=i, operation=H, spec=ops.digest(home / "spec.json")),
        )
        ops.save(home / "receipt.json", dict(job_id=str(i)))
        ops.save(home / "closed.json", dict(job_id=str(i), status="job_succeeded"))
        (home / "exit").write_text("0 1\n")
    assert [a[1]["sequence"] for a in ledger.attempts(tmp_path, NAME)] == [1, 2]
    (home / "exit").write_text("1 1\n")
    with pytest.raises(ValueError, match="unclean"):
        ledger.attempts(tmp_path, NAME)


def test_no_unregistered_cli_access():
    args = ["--private", "private", "--pilot", "pilot"]
    for parts in (
        ["operation", "--commit", H],
        ["smoke", "--commit", H, "--data", "other"],
        ["operation", "--commit", H, "--authorization", H, "--operation", H, "--teacher", "x"],
        ["smoke", "--commit", H, "--sub"],
    ):
        with pytest.raises(SystemExit):
            parser().parse_args(args + parts)


def test_smoke_can_never_replace_outputs(tmp_path):
    out = tmp_path / "results" / mission.smoke_id(H)
    out.mkdir(parents=True)
    with pytest.raises(ValueError, match="already exists"):
        mission.smoke_command(tmp_path, H)

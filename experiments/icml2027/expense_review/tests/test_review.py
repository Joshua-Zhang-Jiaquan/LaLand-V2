from copy import deepcopy
import json
from pathlib import Path
import pytest
from expense_review import review as r


def published():
    return Path(__file__).resolve().parents[4] / "results/icml2027"


def test_counts_and_bills():
    public = published()
    result = r.read(public / "qualification" / "billed-37.json")
    assert result["approved"] is result["live"] is False
    for key, value in r.summarize(result["attempts"]).items():
        assert value == result[key]
    assert r.screens(result["attempts"], public) == result["matched_screen_reports"] == 23
    assert result["closed"] == 37 and result["excluded_pilot_receipts"] == 3
    assert result["gpu_ms"] == 179672000 and result["unresolved"] == 1
    bad = deepcopy(result["attempts"])
    next(x for x in bad if x["run"] == "s07-evidence-s42")["running_ms"] += 1
    with pytest.raises(ValueError, match="bill"):
        r.screens(bad, public)


def item():
    req = dict(
        name="laland-v2-ic27-review-001",
        task_priority=4,
        command="example",
        framework="pytorch",
        project_id="p",
        workspace_id="w",
        logic_compute_group_id="g",
        framework_config=[dict(instance_count=1)],
        max_running_time_ms="60000",
    )
    got = dict(
        req,
        gpu_count=0,
        job_id="hidden value",
        framework_config=[
            dict(
                instance_count=1,
                gpu_count=8,
                resource_spec_price=dict(
                    gpu_count=8, gpu_type="NVIDIA_H100_SXM_80G", logic_compute_group_id="g"
                ),
            )
        ],
    )
    return (
        req,
        got,
        dict(name="review/001", phase="diagnose"),
        dict(id="review", minutes=1, phase="diagnose"),
    )


@pytest.mark.parametrize("error", ["command", "cards", "count", "priority", "max", "group", "time"])
def test_identity(error):
    req, got, m, spec = item()
    assert r.verify_request(req, got, m, spec, "review", "001") == 1
    if error == "command":
        req["command"] = "changed"
    elif error == "cards":
        got["framework_config"][0]["gpu_count"] = 4
    elif error == "count":
        req["framework_config"][0]["instance_count"] = 2
    elif error == "priority":
        got["task_priority"] = 3
    elif error == "max":
        got["max_running_time_ms"] = "0"
    elif error == "group":
        got["framework_config"][0]["resource_spec_price"]["logic_compute_group_id"] = "different"
    elif error == "time":
        spec["minutes"] = True
    with pytest.raises(ValueError):
        r.verify_request(req, got, m, spec, "review", "001")


def test_reconciliation_replay(tmp_path):
    def save(path, x):
        path.write_text(json.dumps(x))
        return r.digest(path.read_bytes())

    private = tmp_path / "owner"
    w = private / "ledger/review/001"
    w.mkdir(parents=True)
    (private / "dispatch.lock").touch()
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    save(pilot / "receipt-001.json", dict(Result=dict(job_id="prior")))
    req, got, m, spec = item()
    source = "a" * 64
    release = private / "release" / source
    release.mkdir(parents=True)
    m.update(
        commit=source, spec=save(w / "spec.json", spec), release=save(release / "files.sha256", {})
    )
    for name, value in (("request", req), ("receipt", got), ("manifest", m)):
        save(w / (name + ".json"), value)
    z = r.collect(private, pilot, tmp_path)
    assert z["unresolved"] == 1 and z["closed"] == z["gpu_ms"] == 0
    assert "hidden value" not in json.dumps(z)
    with pytest.raises(ValueError, match="duplicate"):
        r.entry(private, w, {"hidden value"})
    closed = dict(job_id=got["job_id"], status="job_failed", running_time_ms="333")
    save(w / "closed.json", closed)
    x = r.collect(private, pilot, tmp_path)
    assert x["gpu_ms"] == 8 * 333 and x["closed"] == 1 and x["unresolved"] == 0
    for change in (dict(status="job_restarting"), dict(running_time_ms=None), dict(job_id="prior")):
        save(w / "closed.json", dict(closed, **change))
        with pytest.raises(ValueError):
            r.collect(private, pilot, tmp_path)
    save(w / "closed.json", closed)
    save(w / "spec.json", {})
    with pytest.raises(ValueError, match="specification"):
        r.collect(private, pilot, tmp_path)


@pytest.mark.parametrize("value", [True, -1, 0.1, " 88", "-40", "", None])
def test_duration(value):
    with pytest.raises(ValueError):
        r.integer(value)

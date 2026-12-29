from types import SimpleNamespace
from pathlib import Path
import shlex
import pytest

from context_ops import __main__ as cli, registry as r
from ops import controller as ops


def test_disjoint():
    covered = [i for row in r.GROUPS.values() for i in row] + [17, 21, 22, 23, 24]
    assert sorted(covered) == list(range(7, 39))
    with pytest.raises(ValueError):
        r.specification("confirmation")


def fake_endpoint(src):
    recipe = r.Recipe(**src["config"]).fixed()
    sha = r.ops.digest(Path(__file__))
    common = dict(recipe=recipe, world=8, seed=42, source=sha, step=512)
    return (
        dict(sha256=sha, tokens=268435456, release_sha256=sha, **common),
        dict(checkpoint=sha, positions=268435456, split="development", status="complete", **common),
    )


@pytest.mark.parametrize("group", r.GROUPS)
def test_closure(group):
    spec = r.specification(group)
    expected = []
    for src in r.screens(group):
        r.endpoint(src, *fake_endpoint(src))
        expected.append("results/" + src["id"] + "/step-000512.pt")
    assert expected == spec["checkpoints"]
    assert spec["minutes"] == 45 and spec["phase"] == "evaluate"


@pytest.mark.parametrize(
    "key,val",
    [
        ("seed", 43),
        ("step", 2048),
        ("checkpoint", "f" * 64),
        ("world", 16),
        ("split", "confirmation"),
        ("positions", 268435455),
        ("recipe", {}),
        ("status", "partial"),
    ],
)
def test_wrong_report(key, val):
    src = r.screens("decoder")[0]
    side, rep = fake_endpoint(src)
    with pytest.raises(ValueError):
        r.endpoint(src, side, dict(rep, **{key: val}))


@pytest.fixture
def packet(tmp_path, monkeypatch):
    d = tmp_path / "private"
    w = tmp_path / "pilot"
    (w.parent / "hl-next16").mkdir()
    (w.parent / "hl-next16" / "hold").touch()
    w.mkdir()
    ops.save(w / "request-003.json", dict(gpu_count=8))
    ops.save(w / "receipt-003.json", {"Result": {"job_id": "old"}})
    args = SimpleNamespace(group="decoder", commit="a" * 64, submit=False)
    for src in r.screens(args.group):
        name = src["id"]
        side, rep = fake_endpoint(src)
        wdir = d / "ledger" / name / "001"
        wdir.mkdir(parents=True)
        ops.save(wdir / "spec.json", src)
        ops.save(wdir / "manifest.json", dict(release=side["release_sha256"]))
        ops.save(wdir / "closed.json", dict(job_id="fake", status="job_succeeded"))
        ops.save(wdir / "receipt.json", dict(job_id="fake"))
        (wdir / "exit").write_text("0 10")
        results = d / "results" / name
        results.mkdir(parents=True)
        (results / "step-000512.pt").write_bytes(Path(__file__).read_bytes())
        ops.save(results / "step-000512.json", side)
        reports = d / "screen" / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        ops.save(reports / (name + ".json"), rep)

    def inputs(d, w, s):
        return {name: ops.digest(d / name) for name in s["checkpoints"]}

    monkeypatch.setattr(ops, "check_inputs", inputs)
    monkeypatch.setattr(cli, "code", lambda *a, **k: (ops.REPO, "b" * 64))
    monkeypatch.setattr(ops, "validate_template", lambda *a: None)
    monkeypatch.setattr(ops, "verify", lambda *a: None)
    sent = []

    def scheduler(op, data):
        if op == "CreateJob":
            sent.append(ops.read(data))
            return {"job_id": "test"}
        assert op == "GetJob"
        return dict(job_id=data["job_id"], status="job_queuing")

    monkeypatch.setattr(ops, "q", scheduler)
    cap = dict(committed=24, charged_and_reserved={"evaluate": 0}, states={})
    monkeypatch.setattr(ops, "account", lambda *a: cap)
    return d, w, args, sent, cap


def test_replay(packet):
    d, w, args, sent, cap = packet
    job = d / "ledger/context-decoder/001"
    assert cli.admit(d, w, args)["dry_run"] and not job.exists() and not sent
    args.submit = True
    assert cli.admit(d, w, args)["job"] == "test"
    (request,) = sent
    cmd = shlex.split(request["command"])
    assert cmd[0] == "bash" and cmd[1].endswith("/context_ops/worker.sh")
    assert request["max_running_time_ms"] == "2700000"
    launch = cli.verify(job, d, w, cmd[-1])
    assert launch[launch.index("--module") + 1] == "context_dev"
    assert "--nproc-per-node=8" in launch and "--oracle" not in launch
    with pytest.raises(ValueError, match="already attempted"):
        cli.admit(d, w, args)
    (d / "screen/reports/s25-hl-ar-s42.json").write_text("{}")
    with pytest.raises((ValueError, KeyError)):
        cli.verify(job, d, w, cmd[-1])


def test_narrowed_before_send(packet, monkeypatch):
    d, w, args, sent, cap = packet
    accounts = iter([cap, dict(cap, committed=32)])
    monkeypatch.setattr(ops, "account", lambda *a: next(accounts))
    args.submit = True
    with pytest.raises((RuntimeError, ValueError), match="commitment"):
        cli.admit(d, w, args)
    assert not sent


def test_payload_modified(packet):
    d, w, args, sent, cap = packet
    (d / "results/s25-hl-ar-s42/step-000512.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="payload changed"):
        cli.admit(d, w, args)
    assert not sent


def test_cost_observer_is_not_a_second_prefix_panel():
    assert "suffix" not in r.GROUPS
    spec = r.specification("suffix")
    assert spec["phase"] == "evaluate" and spec["minutes"] == 90
    assert spec["checkpoints"] == [
        "results/s17-lexical-s42/step-000512.pt",
        "results/s21-local-s42/step-000512.pt",
        "results/s27-flat-s42/step-000512.pt",
        "results/s28-flat-loop-s42/step-000512.pt",
    ]


def test_incomplete_observer_code(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.ledger, "release", lambda *args, **kw: (tmp_path, "e" * 64))
    with pytest.raises(ValueError, match="missing suffix observer"):
        cli.code(tmp_path, "b" * 64, worker=False, group="suffix")


def test_suffix_external_commitments():
    r.check_suffix(r.SUFFIX_PINS)
    with pytest.raises(ValueError):
        r.check_suffix(reversed(r.SUFFIX_PINS))
    with pytest.raises(ValueError):
        r.check_suffix(["f" * 64] * 4)

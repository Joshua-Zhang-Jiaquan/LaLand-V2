from copy import deepcopy
import pytest
from evaluation.long_context import digest
from finalist_worker import contract as c, evidence, run
from .fakes import setup, plan, execute


def verify(x):
    return evidence.verify(x.plan_path, expected=x.expected, out=x.out, receipt=x.receipt)


def test_eight_mock_ranks_and_shared_terminal(tmp_path, monkeypatch):
    x = execute(plan(setup(tmp_path, monkeypatch)), monkeypatch)
    report = verify(x)
    assert c.indices(x.plan) == [0, 1, 2] and set(report["arms"]) == {"loop", "ar"}
    assert report["arms"]["loop"]["rescore"]["checkpoint"] == x.pins[0]
    assert set(report["arms"]["loop"]["serving"]) == {"positions", "gpu_hours"}
    assert report["arms"]["ar"]["terminal_rescore"]["checkpoint"] == x.pins[2]
    assert set(report["arms"]["ar"]["serving"]) == {"positions"}
    assert report["index"]["world"] == 8 and report["index"]["serving_rank"] == 0
    assert report["index"]["observed_h100_hours"] == 8 * report["index"]["worker_seconds"] / 3600
    assert report["index"]["profile_h100_hours"] > 0
    assert x.out.stat().st_mode & 0o777 == 0o700
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in x.out.iterdir())
    assert not any(str(tmp_path) in p.read_text() for p in x.out.iterdir())


@pytest.mark.parametrize(
    "records",
    [
        (("loop", 510), ("loop", 2048)),
        (("loop", 512), ("loop", 2048)),
        (("loop", 701),),
        (("loop", 701), ("loop", 702)),
        (("loop", 2048), ("loop", 945)),
        (("loop", 701), ("ar", 2048), ("loop", 2048)),
        (("loop", 2048), ("loop", 2048), ("loop", 2048)),
        tuple((f"arm{i}", 2048) for i in range(5)),
        tuple((f"arm{i}", 2048) for i in range(9)),
    ],
)
def test_incomplete_duplicate_or_oversize_commitment(tmp_path, monkeypatch, records):
    x = setup(tmp_path, monkeypatch, records)
    with pytest.raises(ValueError):
        plan(x)
    assert not x.plan_path.exists()


def test_four_arms_both_budgets_and_identity(tmp_path, monkeypatch):
    records = [(f"arm{i}", step) for i in range(4) for step in (900 + i, 2048)]
    x = plan(setup(tmp_path, monkeypatch, records))
    assert c.indices(x.plan) == list(range(8))
    for k, bad in (("release", digest("x")), ("sha256", x.pins[2]), ("recipe", digest("changed"))):
        changed = deepcopy(x.plan)
        changed["items"][1][k] = bad
        with pytest.raises(ValueError):
            c.validate(changed)
    with pytest.raises(FileExistsError):
        plan(x)


def test_wrong_workload_panel_or_split_never_permitted(tmp_path, monkeypatch):
    x = plan(setup(tmp_path, monkeypatch))
    for k, bad in (
        ("split", "test"),
        ("panel", digest("test")),
        ("workload", digest("other")),
        ("serving_rank", 1),
        ("precision", "fp32"),
        ("world", 1),
    ):
        with pytest.raises(ValueError):
            c.validate(dict(x.plan, **{k: bad}))
    x.workload = digest("wrong")
    with pytest.raises(ValueError, match="workload"):
        plan(x)
    monkeypatch.setattr(c.evaluate, "PANEL", digest("unapproved"))
    with pytest.raises(ValueError, match="development-only"):
        c.fixed()


def test_reject_mismatched_sequence_before_scoring(tmp_path, monkeypatch):
    x = plan(setup(tmp_path, monkeypatch))

    class Unstarted:
        rank = 0

        def wait(self):
            pytest.fail("entered scoring after rejected preflight")

    wrong = list(reversed(x.paths))
    with pytest.raises(ValueError, match="checkpoint"):
        run.execute(
            Unstarted(),
            root=x.root,
            paths=wrong,
            plan_path=x.plan_path,
            expected=x.expected,
            out=x.out,
        )
    with pytest.raises(ValueError, match="digest"):
        c.load_plan(x.plan_path, digest("unapproved"))
    with pytest.raises(ValueError, match="checkpoint"):
        c.prepare(x.paths, x.pins[:1], x.root, x.workload, x.out)
    assert not x.out.exists()


def test_payload_and_metadata_changes(tmp_path, monkeypatch):
    x = setup(tmp_path, monkeypatch, (("loop", 2048),))
    p = x.paths[0]
    initial = p.read_bytes()
    p.write_bytes(b"modified")
    with pytest.raises(ValueError, match="payload"):
        plan(x)
    p.write_bytes(initial)
    s = p.with_suffix(".json")
    changed = dict(c.read(s), split="test")
    s.write_bytes(c.encode(changed))
    with pytest.raises(ValueError, match="split"):
        plan(x)


def test_complete_and_per_entry_replay_detect_repacked_tampering(tmp_path, monkeypatch):
    x = execute(plan(setup(tmp_path, monkeypatch, (("loop", 2048),))), monkeypatch)
    path = x.out / "measurement-000.json"
    raw = c.read(path)
    path.write_bytes(c.encode(dict(raw, seconds=99.0)))
    with pytest.raises(ValueError, match="digest"):
        verify(x)
    final = x.out / "complete.json"
    receipt = c.read(final)
    for key in (
        "net",
        "summary",
        "source",
        "rank",
        "identity",
        "hours",
        "hardware",
        "output",
        "workload",
    ):
        altered = deepcopy(raw)
        if key == "net":
            altered["rescore"]["development"]["domains"]["english"]["net"] += 1
        elif key == "summary":
            altered["serving"]["cells"][0]["summary"]["gpu_seconds_per_token"] *= 2
        elif key == "source":
            altered["workers"][0]["shard"]["part"]["trials"][0]["source"] = "bogus"
        elif key == "rank":
            altered["workers"][1]["rank"] = 7
        elif key == "identity":
            altered["workers"][0]["identity"]["sha256"] = digest("different")
        elif key == "hours":
            altered["seconds"] *= 0.99
        elif key == "hardware":
            altered["workers"][0]["hardware"]["device"] = "cpu"
        elif key == "output":
            altered["serving"]["cells"][0]["output_sha256"] = "invalid"
        else:
            altered["serving"]["cells"][3]["workload"] = digest("other")
        path.write_bytes(c.encode(altered))
        receipt["files"][path.name] = c.sha(path)
        final.write_bytes(c.encode(receipt))
        x.receipt = c.sha(final)
        with pytest.raises(ValueError):
            verify(x)


def test_reject_ancillary_and_incomplete_outputs(tmp_path, monkeypatch):
    x = execute(plan(setup(tmp_path, monkeypatch, (("loop", 2048),))), monkeypatch)
    extra = x.out / "extra.json"
    extra.write_text("{}")
    with pytest.raises(ValueError, match="unexpected"):
        verify(x)
    extra.unlink()
    (x.out / "index.json").unlink()
    with pytest.raises(ValueError, match="missing"):
        verify(x)


def test_strict_json_and_reference_links(tmp_path):
    file = tmp_path / "fixture.json"
    for raw in (b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":1}'):
        file.write_bytes(raw)
        with pytest.raises(ValueError):
            c.read(file)
    alias = tmp_path / "linked.json"
    alias.symlink_to(file)
    with pytest.raises(ValueError):
        c.read(alias)


def test_frozen_loader_checks_embedded_metadata_on_cpu(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import json
    import model
    import torch

    path = tmp_path / "tiny.pt"
    maker = lambda: model.LaLaLanD(model.tiny(True)).float()
    recipe = SimpleNamespace(id="loop", model="research", build=maker)
    meta = dict(
        recipe={"model": "research"}, source=digest("source"), seed=42, step=2048, tokens=1073741824
    )
    torch.save(dict(meta=meta, model=maker().state_dict(), optimizer={"state": {1: 1}}), path)
    path.with_suffix(".json").write_text(json.dumps(dict(meta, sha256=c.sha(path))))
    monkeypatch.setattr(c.frozen, "_validate_research", lambda meta, root: recipe)
    monkeypatch.setattr(c.frozen, "_gather", lambda obj: [obj] * 8)
    monkeypatch.setattr(c.frozen.dist, "barrier", lambda: None)
    m, identity = c.frozen.load(path, tmp_path, torch.device("cpu"), 0)
    assert not m.training and identity["sha256"] == c.sha(path)
    path.with_suffix(".json").write_text(json.dumps(dict(meta, step=1024, sha256=c.sha(path))))
    with pytest.raises(ValueError, match="receipt"):
        c.frozen.load(path, tmp_path, torch.device("cpu"), 0)


def test_cli_prepare_and_private_verify(tmp_path, monkeypatch, capsys):
    import json
    import os
    from finalist_worker.__main__ import main

    before = os.umask(0o077)
    try:
        x = setup(tmp_path, monkeypatch, (("loop", 2048),))
        main(
            [
                "prepare",
                "--data",
                str(x.root),
                "--checkpoint",
                str(x.paths[0]),
                "--sha256",
                x.pins[0],
                "--workload",
                x.workload,
                "--out",
                str(x.plan_path.parent),
            ]
        )
        result = json.loads(capsys.readouterr().out)
        assert set(result) == {"plan_sha256", "arguments"}
        x.expected = result["plan_sha256"]
        x.plan = c.load_plan(x.plan_path, x.expected)
        execute(x, monkeypatch)
        main(
            [
                "verify",
                "--plan",
                str(x.plan_path),
                "--out",
                str(x.out),
                "--expected",
                x.expected,
                "--receipt",
                x.receipt,
            ]
        )
        result = json.loads(capsys.readouterr().out)
        assert result == dict(verified=True, arms=1, measurements=1, complete_sha256=x.receipt)
        with pytest.raises(SystemExit):
            main(
                [
                    "prepare",
                    "--data",
                    str(x.root),
                    "--checkpoint",
                    str(x.paths[0]),
                    "--sha256",
                    x.pins[0],
                    "--workload",
                    x.workload,
                    "--out",
                    str(x.plan_path.parent),
                    "--split",
                    "test",
                ]
            )
    finally:
        os.umask(before)


def test_no_unknown_trainer_or_invalid_accounting(tmp_path, monkeypatch):
    x = execute(plan(setup(tmp_path, monkeypatch, (("loop", 2048),))), monkeypatch)
    record = c.read(x.out / "measurement-000.json")
    with pytest.raises(ValueError, match="serving samples"):
        evidence.summarize(
            x.plan,
            0,
            dict(
                record,
                profile_seconds=1e-12,
                serving=dict(record["serving"], cells=_larger_cells(x)),
            ),
        )
    record["serving"]["cells"][0]["peak_reserved_bytes"] = 0
    with pytest.raises(ValueError, match="memory"):
        evidence.summarize(x.plan, 0, record)
    record["identity"]["source"] = digest("unknown")
    with pytest.raises(ValueError, match="loaded model"):
        evidence.summarize(x.plan, 0, record)


def _larger_cells(x):
    from finalist_dev.tests.fakes import serving_record

    return serving_record(x.pins[0], x.manifest, scale=1.0)["cells"]

"""Synthetic prompts and fabricated outputs. Never load a checkpoint or private case."""

import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from distant_sums import __main__ as cli
from distant_sums import custody as c
from distant_sums.metrics import grade
from distant_sums.panel import LANGUAGES, SPANS, VERSION, family, fingerprint
from distant_sums.tests.test_distant_sums import oracle


def identity(step=128, arm="F2"):
    return dict(
        arm=arm,
        cycle=4,
        step=step,
        seed=42,
        source="a" * 64,
        release="b" * 64,
        checkpoint=fingerprint(arm),
        positions=sum(n * b for _, n, b in c.STEPS[:step]),
    )


@pytest.mark.parametrize("i,step", enumerate((1, 8835, 10883, 11395, 11651)))
def test_stage_bounds(i, step):
    record = identity(max(step, 120))
    c.validate(record, record["checkpoint"], SPANS[i])
    if i:
        with pytest.raises(ValueError):
            c.validate(identity(step - 1), record["checkpoint"], SPANS[i])
    for k, v in (
        ("cycle", 2),
        ("positions", 1),
        ("arm", "FB"),
        ("step", 11779),
        ("source", None),
    ):
        with pytest.raises(ValueError):
            c.validate(dict(record, **{k: v}), record["checkpoint"], SPANS[0])


def test_future_stage_rejected_before_load(tmp_path, monkeypatch):
    from distant_sums import reader

    path = tmp_path / "future.pt"
    path.write_bytes(b"synthetic")
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    x = identity()
    c.emit(
        path.with_suffix(".json"),
        dict(
            recipe=dict(arm=x["arm"], cycle=x["cycle"]),
            seed=x["seed"],
            world=8,
            source=x["source"],
            release_sha256=x["release"],
            tokens=x["positions"],
            sha256=expected,
            step=x["step"],
        ),
    )
    monkeypatch.setattr(
        reader.torch, "load", lambda *_args, **_kwargs: pytest.fail("loaded")
    )
    with pytest.raises(ValueError, match="unentered"):
        reader.load(path, expected, 524288)


def test_legacy_gate():
    assert c.valid_pin(c.ORIGINAL) and c.valid_pin(c.LEGACY)
    x = identity()
    meta = c.registration(x, x["checkpoint"], c.ORIGINAL, 16384, legacy=True)
    assert set(meta) == {"version", "panel", "span", "identity"}
    for altered, panel in (
        (identity(2048), c.ORIGINAL),
        (identity(120), c.ORIGINAL),
        (x, "c" * 64),
    ):
        with pytest.raises(ValueError, match="legacy scope"):
            c.registration(altered, x["checkpoint"], panel, 16384, legacy=True)
    c.validate(dict(identity(512), cycle=3), x["checkpoint"], 16384)
    with pytest.raises(ValueError):
        c.validate(dict(identity(512), cycle=3), x["checkpoint"], 65536)


def test_probability_route_and_negative_control():
    f = family(np.arange(16384, dtype=np.uint32), 16384, "english", 0)
    for k, v in [
        ("digits", [0.0] * 10),
        ("digits", [-20.0] * 10),
        ("pages", [-1, -1]),
        ("generated", [f.labels[1][0], 15, 15]),
        ("generated", [198, 15, 15]),
    ]:
        rows = oracle(f)
        rows[0]["live"][k] = v
        with pytest.raises(ValueError):
            grade(f, rows, arm="F2")
    rows = oracle(f)
    rows[0]["feedback_off"]["generated"][1] = 198
    for arm in ("H1", "F1"):
        with pytest.raises(ValueError, match="feedback"):
            grade(f, rows, arm=arm)
    grade(f, rows, arm="H2")


@pytest.fixture
def inventory(monkeypatch):
    doc = np.arange(16384, dtype=np.uint32) % 97
    items = [family(doc, 16384, lang, i) for lang in LANGUAGES for i in range(20)]
    pin = fingerprint([f.pin() for f in items])
    monkeypatch.setattr(cli, "families", lambda *_: iter(items))
    return items, pin


def receipt(path, count=41):
    # Independently reproduce the documented external hash with coreutils.
    return hashlib.sha256(
        subprocess.check_output(["sha256sum", *c.NAMES[:count]], cwd=path)
    ).hexdigest()


def test_old_directory_is_read_only(tmp_path, monkeypatch, inventory, capsys):
    items, panel = inventory
    monkeypatch.setattr(c, "ORIGINAL", panel)
    args = ["distant_sums", "regrade-241872d", "--pilot", "unused", "--panel", panel]
    for arm, prefix in (("F2", ""), ("F1", "base-")):
        folder = tmp_path / arm
        folder.mkdir()
        (folder / "summary.json").write_text("{}")  # excluded from the raw receipt
        x = identity(128, arm)
        meta = dict(version=VERSION, panel=panel, span=16384, identity=x)
        c.emit(folder / "bind.json", meta)
        for f, name in zip(items, c.NAMES[1:], strict=True):
            c.emit(
                folder / name,
                dict(reader=fingerprint(meta), pin=f.pin(), rows=oracle(f)),
            )
        args += [
            "--private" if not prefix else "--base",
            str(folder),
            f"--{prefix}expected",
            x["checkpoint"],
            f"--{prefix}receipt",
            receipt(folder),
        ]
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["implementation"] == c.LEGACY
    assert result["receipt"] == receipt(tmp_path / "F2")
    assert result["baseline_receipt"] == receipt(tmp_path / "F1")
    assert result["paired_models"]["exact"]["gain"] == 0
    with pytest.raises(ValueError, match="implementation"):
        cli.replay(
            folder,
            panel,
            None,
            16384,
            expected=x["checkpoint"],
            receipt=receipt(folder),
        )
    args[-1] = "0" * 64
    with pytest.raises(ValueError, match="receipt"):
        cli.main()


def test_new_run_resume_and_tamper(tmp_path, monkeypatch, inventory):
    from distant_sums import reader

    items, panel = inventory
    x = identity()
    model = (object(), x)
    answers = {id(f.prefixes): oracle(f) for f in items}

    def replay(run=None, pin=None):
        result, _ = cli.replay(
            tmp_path, panel, None, 16384, expected=x["checkpoint"], receipt=pin, run=run
        )
        return result

    def partial(_, p):
        if p is items[3].prefixes:
            raise InterruptedError
        return answers[id(p)]

    monkeypatch.setattr(reader, "read_family", partial)
    with pytest.raises(InterruptedError):
        replay(model)
    with pytest.raises(ValueError, match="receipt"):
        replay(model)
    partial_pin = receipt(tmp_path, 4)
    with pytest.raises(ValueError, match="incomplete"):
        replay(pin=partial_pin)
    monkeypatch.setattr(reader, "read_family", lambda _, p: answers[id(p)])
    result = replay(model, partial_pin)
    final = receipt(tmp_path)
    assert result == replay(pin=final) and result["receipt"] == final
    with monkeypatch.context() as patch:
        patch.setattr(c, "implementation", lambda _: "0" * 64)
        with pytest.raises(ValueError, match="implementation"):
            replay(pin=final)
    name = tmp_path / c.NAMES[1]
    changed = json.loads(name.read_text())
    changed["rows"][0]["live"]["generated"][2] = 198
    name.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="receipt"):
        replay(pin=final)
    with pytest.raises(ValueError, match="binding"):
        replay(pin=receipt(tmp_path))

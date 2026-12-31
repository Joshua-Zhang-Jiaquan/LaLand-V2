"""Invented records, no reference snapshots or GPU access."""

import json
import sys

import pytest
import qwen4b
import torch
from iterative import comparison as c
from qwen4b import comparison as four
from reference_audit import snapshot
from reference_probe import __main__ as cli
from reference_probe import protocol as p


@pytest.fixture
def fake_cuda(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    for k, v in dict(
        is_available=True,
        is_bf16_supported=True,
        reset_peak_memory_stats=None,
        synchronize=None,
        max_memory_allocated=2**36,
        get_device_name="fake",
    ).items():
        monkeypatch.setattr(torch.cuda, k, lambda result=v: result)
    monkeypatch.setattr(c, "verify_snapshot", lambda folder: p._identity(c.MODEL))
    monkeypatch.setattr(qwen4b, "verify_snapshot", lambda folder: p._identity(qwen4b.PRIMARY))

    monkeypatch.setattr(four, "verify_snapshot", qwen4b.verify_snapshot)

    def fake_load(folder, model, cap, positions):
        return (
            None,
            None,
            dict(
                positions=cap,
                rope=c.rope(cap),
                vocabulary=248320,
                scale=1 if cap == c.NATIVE else 1.0693147180559945,
                kv_bytes=4096,
                assigned=snapshot.ASSIGNED if model == c.MODEL else snapshot.CANDIDATE,
            ),
        )

    def fake_compare(net, head, ids, assigned):
        return dict(
            positions=len(ids),
            sampled=list(p.selected(len(ids))),
            finite_logits_per_pass=len(ids) * 248320,
            max_abs=0.2,
            rms=0.01,
            total_variation=0.01,
            same_greedy=True,
        )

    monkeypatch.setattr(p, "load_verified", fake_load)
    monkeypatch.setattr(p, "compare", fake_compare)
    monkeypatch.setattr(
        p,
        "loader",
        lambda: dict(
            backend="flash_attention_2",
            dtype="bf16",
            packages={"transformers": "5.3.0"},
            limits=dict(p.LIMITS),
        ),
    )


def _records(model=c.MODEL):
    return {str(n): p.run(None, model, n, n) for n in p.TIERS}


def _verify(rows, model=c.MODEL):
    return p.validation(
        rows,
        expected={k: c.digest(v) for k, v in rows.items()},
        model=model,
        registered_loader=c.digest(p.loader()),
    )


@pytest.mark.parametrize("model", p.MODELS)
def test_validation_fits_locked_comparison(fake_cuda, model):
    records = _records(model)
    identity = p._identity(model)
    primary = model == qwen4b.PRIMARY
    if not primary:
        assert (
            identity["checkpoint"]
            == "821124755d49fdb3a564e0cae43e0ef037be3f4620624deacdb7fbd42429495b"
        )
    lock = dict(
        version="qwen4b-v1" if primary else "qwen9b-v1",
        qwen=identity,
        candidate=c.digest("fake-candidate"),
        candidate_parameters=201000000,
        candidate_tokenizer=snapshot.NEX,
        qwen_parameters=4205751296 if primary else 9000000000,
        hierarchy=False,
        source=c.SOURCE_SHA256,
        panels={k: c.digest(k) for k in c.SUITES},
        workloads={k: c.digest(k) for k in c.CELLS},
        loader=c.digest(p.loader()),
        validation=_verify(records, model),
    )
    for k in (
        "prompts",
        "scorers",
        "exclusions",
        "output_limits",
        "contamination",
        "isolated_execution",
        "hardware",
    ):
        lock[k] = c.digest(k)
    preflight = four.preflight if primary else c.preflight
    preflight(lock, registered=c.digest(lock), folder=None)
    with pytest.raises(ValueError):
        _verify(records, c.MODEL if primary else qwen4b.PRIMARY)


@pytest.mark.parametrize(
    "path,bad",
    [
        ("status", "partial"),
        ("cap", c.NATIVE),
        ("stream", "wrong"),
        ("runtime.rope.factor", 1.0),
        ("runtime.assigned", 248320),
        ("peak_bytes", 0),
        ("runtime.kv_bytes", 0),
        ("endpoint.positions", 4096),
        ("smoke.sampled", [258]),
        ("endpoint.finite_logits_per_pass", 0),
        ("endpoint.same_greedy", 1),
        ("endpoint.rms", 0.051),
        ("endpoint.max_abs", 0.51),
        ("smoke.total_variation", 0.021),
        ("loader.backend", "unregistered"),
    ],
)
def test_mutation_fails_even_if_rehashed(fake_cuda, path, bad):
    rows = _records()
    item = rows[str(c.EXTENDED)]
    keys = path.split(".")
    for k in keys[:-1]:
        item = item[k]
    item[keys[-1]] = bad
    with pytest.raises(ValueError):
        _verify(rows)


def test_two_separate_hashes_required(fake_cuda):
    rows = _records()
    pins = {k: c.digest(v) for k, v in rows.items()}
    rows[str(c.EXTENDED)]["device"] = "changed"
    with pytest.raises(ValueError):
        p.validation(rows, expected=pins, model=c.MODEL, registered_loader=c.digest(p.loader()))
    del rows[str(c.NATIVE)]
    with pytest.raises(ValueError):
        _verify(rows)


def test_fail_closed_statuses(fake_cuda, monkeypatch):
    def run():
        return p.run(None, c.MODEL, c.EXTENDED, 4096)

    assert run()["status"] == "partial"
    monkeypatch.setattr(p, "compare", lambda *args: dict(same_greedy=False))
    assert run()["status"] == "mismatch"
    for exc, want in [
        (torch.cuda.OutOfMemoryError, "oom"),
        (RuntimeError, "failed"),
        (p.Truncated, "truncated"),
    ]:

        def fail(*args, err=exc):
            raise err("private details")

        monkeypatch.setattr(p, "load_verified", fail)
        row = run()
        assert row["status"] == want and "private details" not in str(row)
    monkeypatch.setattr(c, "verify_snapshot", lambda folder: p._identity(qwen4b.PRIMARY))
    assert run()["phase"] == "snapshot"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert run()["status"] == "unsupported"


def test_private_output(fake_cuda, tmp_path, monkeypatch, capsys):
    out = tmp_path / "probe.json"
    args = [
        "reference_probe",
        "--folder",
        str(tmp_path / "unused"),
        "--cap",
        str(c.NATIVE),
        "--positions",
        "4096",
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", args)
    assert cli.main() == 0
    record = json.loads(out.read_text())
    assert out.stat().st_mode & 0o777 == 0o600
    assert snapshot.checksum(out) == c.digest(record)
    assert capsys.readouterr().out.strip() == "partial " + c.digest(record)
    with pytest.raises(FileExistsError):
        cli.main()
    args[2] = str(tmp_path)
    with pytest.raises(SystemExit):
        cli.main()

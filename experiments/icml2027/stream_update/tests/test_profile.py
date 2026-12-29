"""Dry rehearsals of the operator path. Fabricated clocks and devices are test inputs only."""

from dataclasses import asdict, dataclass
import json
import os
import sys
import time
from types import SimpleNamespace

import pytest
import torch

from long_training import contract as c
from stream_update import profile as p
from stream_update import __main__ as cli
from stream_update.adapter import SyntheticUpdate
from stream_update.tests.test_evidence import arm, PINS, ADDRESSES


def test_meta_inventory_and_fixed_workload():
    with torch.random.fork_rng(devices=[]):
        a, b = [p.build(m, torch.device("meta")) for m in ("original", "reuse")]
    assert a.cfg == b.cfg
    assert a.cfg.text_vocab == 248070 and a.cfg.max_seq == 524288
    mem = p.capacity.accounting(a)
    assert mem == p.capacity.accounting(b)
    assert (mem["parameters"], mem["trainable_tensors"], mem["checkpoint_tensor_bytes"]) == (
        1011829793,
        270,
        12138812868,
    )
    assert mem["with_gradients_bytes"] - mem["buffers_bytes"] > 14 * (1 << 30)
    for reuse in (False, True):
        sender = SyntheticUpdate(0, reuse)
        assert sender.expected == p.recipe() and sender.schedule.accepts(sender.expected)
        with pytest.raises(ValueError, match="expected the generated"):
            sender(
                None, None, None, 0, 16384, 32, 1, torch.device("cuda"), sender.expected, None, None
            )
    assert p.e.learning_rates()[63] == 0.0002
    assert 0 < p.e.learning_rates()[119] < 0.0002
    with pytest.raises(ValueError, match="unknown"):
        p.build("invalid", torch.device("meta"))


def test_reservation_and_device_guard(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="integer"):
        p.Deadline(time.time() + 1000)
    with pytest.raises(ValueError, match="reservation"):
        p.Deadline(int(time.time()) + 299)
    timer = p.Deadline(int(time.time()) + 1000)
    timer.t0 -= 1000 * 10**9
    with pytest.raises(ValueError, match="reservation"):
        timer.check()
    for k in ("LOCAL_RANK", "RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        monkeypatch.setenv(k, "0" if "RANK" in k else "2")
    out = tmp_path / "no-write"
    mask = os.umask(0o077)
    try:
        with pytest.raises(ValueError, match="eight-rank"):
            p.run("reuse", out, "a" * 64, "b" * 64, int(time.time()) + 1000)
    finally:
        os.umask(mask)
    assert not out.exists()


def test_pinned_archive_mandatory():
    with pytest.raises(ValueError, match="independently pinned"):
        p.source("wrong")


def test_cli_requires_each_receipt_pin(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(p, "source", lambda _: PINS)
    monkeypatch.setattr(p.fixture, "addresses", lambda: ADDRESSES)
    paths = [tmp_path / "a.json", tmp_path / "b.json"]
    hashes = [
        p.scratch.publish(path, arm(mode, index=i))
        for i, (path, mode) in enumerate(zip(paths, p.e.MODES, strict=True))
    ]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stream_update",
            "review",
            "--path",
            *map(str, paths),
            "--sha256",
            *hashes,
            "--release-sha256",
            "a" * 64,
        ],
    )
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report["receipt_sha256"] == hashes
    assert (
        not report["results"]["approved"] and report["results"]["time_criterion_repeated"] is None
    )
    paths[0].write_bytes(paths[0].read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        cli.main()


@dataclass(frozen=True)
class Tiny:
    width: int = 3


class Student(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = Tiny()
        self.write_kv = torch.nn.Linear(self.cfg.width, 2)


def local_run(tmp_path, monkeypatch, mode, *, drift=False):
    """Simulate rank-zero orchestration while executing real optimizer, save, reload and hashes."""
    template = arm(mode)
    torch.manual_seed(294)
    student = Student()
    mem = p.capacity.accounting(student)
    config = c.digest(asdict(student.cfg))
    pins = dict(
        PINS,
        config=config,
        state_bytes=mem["checkpoint_tensor_bytes"],
        min_allocated_bytes=mem["with_gradients_bytes"],
    )
    trace = []

    class Sender:
        def __init__(self, rank, reuse):
            assert rank == 0 and reuse == (mode == "reuse")
            self.bound = SimpleNamespace(
                observations=[SimpleNamespace(casts=1)] * 4 if reuse else []
            )

        def __call__(self, net, opt, data, begin, width, batch, i, device, r, extra, observer):
            assert (begin, width, batch) == ((i - 1) * 32, 16384, 32)
            repeated = i == 2 and i in trace
            trace.append(i)
            opt.zero_grad(set_to_none=True)
            # Use RNG to exercise restoration, then compare every gradient and moment.
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                loss = net.write_kv(torch.randn(2, 3)).float().square().mean()
            if drift and repeated:
                loss = loss * 2
            loss.backward()
            opt.step()
            row = dict(template["rows"][i - 1], seconds=1e-6, throughput=p.e.POSITIONS * 1e6)
            row.pop("step")
            return row

    def gather(v):
        if isinstance(v, str):
            return template["cuda_uuid_sha256"]
        return [v] * 8

    original = p.train.optimizer
    monkeypatch.setattr(
        p,
        "train",
        SimpleNamespace(
            optimizer=lambda m, _: original(m, False), consensus=lambda v: v, gather=gather
        ),
    )
    monkeypatch.setattr(
        p,
        "dist",
        SimpleNamespace(
            init_process_group=lambda *a, **kw: None, destroy_process_group=lambda: None
        ),
    )
    monkeypatch.setattr(
        p,
        "torch",
        SimpleNamespace(
            device=lambda *args: torch.device("cpu"),
            bfloat16=torch.bfloat16,
            cuda=SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(uuid="test")),
        ),
    )
    monkeypatch.setattr(p, "primary", lambda f: f())
    monkeypatch.setattr(p, "local_check", lambda f: f())
    monkeypatch.setattr(p, "DDP", lambda net, **kwargs: net)
    monkeypatch.setattr(p, "build", lambda named, device: student)
    monkeypatch.setattr(p, "SyntheticUpdate", Sender)
    monkeypatch.setattr(p, "source", lambda _: pins)
    monkeypatch.setattr(
        p,
        "fixture",
        SimpleNamespace(
            addresses=lambda: ADDRESSES, bundle=lambda: None, SyntheticTargets=lambda cfg, _: None
        ),
    )
    monkeypatch.setattr(
        p,
        "worker",
        SimpleNamespace(
            environment=lambda _: 0,
            hardware=lambda _: template["devices"][0],
            gather_devices=lambda _: template["devices"],
        ),
    )
    out = tmp_path / mode
    slot = out / ("candidate-stream" if mode == "reuse" else "control-stream")
    path = slot / "stream-comparison.json"
    mask = os.umask(0o077)
    try:
        p.run(mode, out, "a" * 64, "b" * 64, int(time.time()) + 1000)
    finally:
        os.umask(mask)
        assert slot.is_dir() and not (slot / p.scratch.SNAPSHOT).exists()
        if drift:
            assert not path.exists()
    assert trace == [1, 2, 2, *range(3, 121)]
    record = p.p.read_pin(path, p.sha(path))
    p.e.validate(record, pins, ADDRESSES)
    assert record["row_casts"] == ([484] * 8 if mode == "reuse" else None)


@pytest.mark.parametrize("mode", ["original", "reuse"])
def test_dry_run_keeps_receipt_only(tmp_path, monkeypatch, mode):
    with torch.random.fork_rng(devices=[]):
        local_run(tmp_path, monkeypatch, mode)


def test_dry_run_rejects_inexact_restore_and_removes_payload(tmp_path, monkeypatch):
    with torch.random.fork_rng(devices=[]):
        with pytest.raises(ValueError, match="original failed its own"):
            local_run(tmp_path, monkeypatch, "original", drift=True)

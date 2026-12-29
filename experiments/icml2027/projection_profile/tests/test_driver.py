"""Only generated CPU tensors. Stand-ins replace distributed devices and timings."""

import json
import os
import sys
import time
from collections import Counter
from dataclasses import asdict
from types import SimpleNamespace as NS

import pytest
import torch
from long_training import contract as c
from stream_update import state
from stream_update.tests.test_profile import Student as Tiny
from training import train

from projection_profile import __main__ as cli
from projection_profile import driver as d
from projection_profile import projection as op

from .test_evidence import ADDRESSES, example


@pytest.mark.parametrize("mode", op.MODES)
def test_meta_and_cuda_only(mode):
    with torch.random.fork_rng(devices=[]):
        ref = d.build("baseline", torch.device("meta"))
        m = d.build(mode, torch.device("meta"))
    assert d.capacity.accounting(ref) == d.capacity.accounting(m)
    assert m.mode == mode and not m.witness
    with pytest.raises(ValueError, match="prefix"):
        op.edge(
            torch.zeros(3, 2, requires_grad=True), torch.zeros(2, 2).bfloat16(), Counter(), mode
        )
    with pytest.raises(ValueError, match="archive"):
        d.source(c.digest("missing"))


@pytest.mark.parametrize("padded", [False, True])
def test_direct_backward_witness(padded, monkeypatch):
    monkeypatch.setattr(op, "ACTIVE", 7)
    monkeypatch.setattr(op, "WIDTH", 4)
    grad = torch.arange(28).reshape(7, 4).bfloat16() - 12
    context = NS(padded=padded, shape=(10, 4), dtype=torch.float32, witness=Counter())
    with torch.no_grad():
        dx, a, b, c_ = op._Edge.backward(context, grad)
    assert context.witness["backward"] == 1 and a is b is c_ is None
    assert torch.equal(dx[:7], grad.float()) and len(dx) == (10 if padded else 7)
    assert not dx[7:].count_nonzero()


def simulate(tmp_path, monkeypatch, mode, fault):
    template = example(mode)
    out = tmp_path / mode
    ticket = dict(template["permit"], output=c.digest(str(out)), deadline=int(time.time()) + 1200)
    tiny = Tiny()
    mem = d.capacity.accounting(tiny)
    pins = dict(
        template["software"],
        config=c.digest(asdict(tiny.cfg)),
        state_bytes=mem["checkpoint_tensor_bytes"],
        tensors=mem["trainable_tensors"],
    )
    trace, retained = [], []
    if fault == "space":
        monkeypatch.setattr(
            d, "shutil", NS(disk_usage=lambda _: NS(free=0 if len(trace) >= 4 else 1 << 38))
        )

    def build(which, device):
        torch.manual_seed(451)
        m = Tiny()
        m.mode, m.witness = which, Counter()
        return m

    class Sender:
        def __init__(self, rank, reuse):
            assert reuse is True and rank == 0
            self.bound = NS(observations=[NS(forward=20, casts=1, replay=25, projections=500)] * 4)

        def __call__(
            self, m, opt, data, offset, width, batch, i, device, recipe, targets, observer
        ):
            assert (
                offset == (i - 1) * 32 and width == 16384 and batch == 32 and device.type == "cpu"
            )
            trace.append((m.mode, i))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                loss = m.write_kv(torch.randn(2, 3)).float().square().mean()
            if fault == "baseline" and len(trace) == 3 or fault == "fresh" and len(trace) == 4:
                loss = loss * 2
            loss.backward()
            opt.step()
            if fault == "retained" and len(trace) == 3:
                retained.append(next(iter(opt.state.values()))["exp_avg"])
            if m.mode != "baseline":
                m.witness["backward"] += 79 if fault == "edges" else 80
            row = dict(template["rows"][i - 1], seconds=1e-6, throughput=d.old.POSITIONS * 1e6)
            row.pop("step")
            return row

    def gather(v):
        return template["cuda_uuid_sha256"] if isinstance(v, str) else [v] * 8

    monkeypatch.setattr(d, "primary", lambda f: f())
    monkeypatch.setattr(d, "local_check", lambda f: f())
    monkeypatch.setattr(d, "build", build)
    monkeypatch.setattr(d, "source", lambda _: pins)
    monkeypatch.setattr(d, "DDP", lambda m, **kw: m)
    monkeypatch.setattr(d, "SyntheticUpdate", Sender)
    monkeypatch.setattr(d, "Research", Tiny)
    monkeypatch.setattr(d, "op", NS(Student=Tiny, probe=lambda _, refs: template["probe"][0]))
    monkeypatch.setattr(d, "profile", NS(Deadline=d.profile.Deadline, record=state.state))
    monkeypatch.setattr(
        d,
        "train",
        NS(optimizer=lambda m, _: train.optimizer(m, False), consensus=lambda x: x, gather=gather),
    )
    monkeypatch.setattr(
        d,
        "worker",
        NS(
            environment=lambda env: 0,
            hardware=lambda rank: None,
            gather_devices=lambda _: template["devices"],
        ),
    )
    monkeypatch.setattr(
        d,
        "torch",
        NS(
            device=lambda *a: torch.device("cpu"),
            bfloat16=torch.bfloat16,
            cuda=NS(
                get_device_properties=lambda _: NS(uuid="cpu"),
                empty_cache=lambda: None,
                synchronize=lambda _: None,
            ),
        ),
    )
    monkeypatch.setattr(
        d,
        "dist",
        NS(
            init_process_group=lambda *a, **kw: None,
            destroy_process_group=lambda: None,
            barrier=lambda: None,
        ),
    )
    monkeypatch.setattr(
        d,
        "fixture",
        NS(
            WIDTH=16384,
            BATCH=32,
            addresses=lambda: ADDRESSES,
            bundle=lambda: None,
            SyntheticTargets=lambda *a: None,
        ),
    )
    slot = out / ("control-stream" if mode == "cast" else "candidate-stream")
    path = slot / d.FILE
    mask = os.umask(0o077)
    try:
        d.run(ticket, c.digest(ticket), ticket["release"], out)
    finally:
        os.umask(mask)
        assert slot.is_dir() and not (slot / d.scratch.SNAPSHOT).exists()
        if fault:
            assert not path.exists() and len(trace) <= 6
    receipt = d.p.read_pin(path, d.sha(path))
    d.ev.validate(receipt, pins, ADDRESSES)
    assert trace == [("baseline", i) for i in (1, 2, 2)] + [
        (mode, i) for i in (1, 2, 2, *range(3, 121))
    ]
    assert receipt["row_casts"] == [484] * 8


@pytest.mark.parametrize("mode", op.MODES)
def test_complete_cpu_lifecycle(tmp_path, monkeypatch, mode):
    with torch.random.fork_rng(devices=[]):
        simulate(tmp_path, monkeypatch, mode, None)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("baseline", "failed its own"),
        ("fresh", "prerequisite model"),
        ("edges", "missed projection"),
        ("retained", "retained student"),
        ("space", "insufficient scratch"),
    ],
)
def test_reject_before_timing(tmp_path, monkeypatch, fault, message):
    with torch.random.fork_rng(devices=[]), pytest.raises(ValueError, match=message):
        simulate(tmp_path, monkeypatch, "padded", fault)


def test_offline_pins(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    a, b = example("cast"), example("padded", 1)
    monkeypatch.setattr(d, "source", lambda _: a["software"])
    monkeypatch.setattr(cli.fixture, "addresses", lambda: ADDRESSES)
    paths = [tmp_path / "a", tmp_path / "b"]
    receipts = [d.scratch.publish(path, v) for path, v in zip(paths, (a, b), strict=True)]
    permits = [c.digest(v["permit"]) for v in (a, b)]
    args = [
        "projection_profile",
        "review",
        "--release-sha256",
        a["software"]["release"],
        "--path",
        *map(str, paths),
        "--sha256",
        *receipts,
        "--permit-sha256",
        *permits,
    ]
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report["receipt_sha256"] == receipts and report["permit_sha256"] == permits
    assert report["results"]["time_criterion_repeated"] is None
    args[-1] = c.digest("other")
    with pytest.raises(ValueError, match="permit"):
        cli.main()
    args[-1] = permits[1]
    paths[0].write_bytes(paths[0].read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        cli.main()

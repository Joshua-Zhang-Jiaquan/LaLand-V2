"""Only CPU stand-ins for devices and collectives. No GPU entry point is invoked."""

from dataclasses import asdict
import gc
import json
import os
import sys
import time
from types import SimpleNamespace as NS

import pytest
import torch
from long_training import contract as c
from route_profile import __main__, driver as d
from stream_update import state
from stream_update.tests.test_profile import Student as Tiny
from training import train
from transfer_qualify import fixture

from .test_evidence import example, PINS, ADDRESSES


def simulate(folder, monkeypatch, mode, fault):
    proof = example(mode)
    out = folder / mode
    ticket = dict(proof["permit"], output=c.digest(str(out)), deadline=int(time.time()) + 1200)
    model = Tiny()
    mem = d.capacity.accounting(model)
    pins = dict(
        PINS,
        config=c.digest(asdict(model.cfg)),
        state_bytes=mem["checkpoint_tensor_bytes"],
        tensors=mem["trainable_tensors"],
    )
    steps = []

    def build(which, device):
        torch.manual_seed(912)
        m = Tiny()
        m.mode = which
        m.visits = []
        m.take = lambda *args: d.ev.ROUTES[which].copy()
        return m

    class Step:
        def __init__(self, rank, reuse):
            assert rank == 0 and reuse
            self.bound = NS(observations=[NS(forward=20, casts=1, replay=25, projections=500)] * 4)

        def __call__(self, m, opt, bundle, begin, n, b, i, dev, cfg, targets, trace):
            assert dev.type == "cpu" and (n, b, begin) == (16384, 32, 32 * (i - 1))
            steps.append((m.mode, i))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                loss = m.write_kv(torch.randn(2, 3)).float().square().mean()
            if (fault == "replay" and len(steps) == 3) or (fault == "match" and len(steps) == 4):
                loss = loss * 2
            if fault == "route" and len(steps) == 4:
                m.take = lambda *a: d.ev.ROUTES["native"]
            loss.backward()
            opt.step()
            row = dict(proof["rows"][i - 1], seconds=1e-6, throughput=d.old.POSITIONS * 1e6)
            row.pop("step")
            return row

    def gather(x):
        if type(x) is str:
            return proof["cuda_uuid_sha256"]
        if type(x) is dict and "controls" in x:
            return proof["probe"]
        return [x] * 8

    def clean(device, refs):
        assert device.type == "cpu"
        gc.collect()
        assert all(ref() is None for ref in refs)
        refs.clear()

    if fault == "space":
        monkeypatch.setattr(
            d, "shutil", NS(disk_usage=lambda _: NS(free=0 if len(steps) >= 4 else 1 << 40))
        )
    # Substitute the full external boundary. The actual tiny AdamW, scratch restore and
    # clock checks are retained. Calling the CUDA fixture or NCCL would fail this test.
    substitutions = dict(
        primary=lambda f: f(),
        local_check=lambda f: f(),
        build=build,
        source=lambda _: pins,
        DDP=lambda m, **kw: m,
        SyntheticUpdate=Step,
        Research=Tiny,
        Student=Tiny,
        reclaim=clean,
        probe=NS(CUT=4096, run=lambda *_: proof["probe"][0]),
        profile=NS(Deadline=d.profile.Deadline, record=state.state),
        train=NS(
            optimizer=lambda m, _: train.optimizer(m, False), consensus=lambda x: x, gather=gather
        ),
        worker=NS(
            environment=lambda _: 0,
            hardware=lambda _: None,
            gather_devices=lambda _: proof["devices"],
        ),
        torch=NS(
            device=lambda *a: torch.device("cpu"),
            bfloat16=torch.bfloat16,
            cuda=NS(get_device_properties=lambda _: NS(uuid="cpu")),
        ),
        dist=NS(
            init_process_group=lambda *a, **kw: None,
            destroy_process_group=lambda: None,
            barrier=lambda: None,
        ),
        fixture=NS(
            WIDTH=16384,
            BATCH=32,
            addresses=lambda: ADDRESSES,
            bundle=lambda: None,
            SyntheticTargets=lambda *a: None,
        ),
    )
    for name, value in substitutions.items():
        monkeypatch.setattr(d, name, value)
    slot = out / ("control-stream" if mode == "native" else "candidate-stream")
    file = slot / d.FILE
    mask = os.umask(0o077)
    try:
        d.run(ticket, c.digest(ticket), ticket["release"], out)
    finally:
        os.umask(mask)
        assert slot.is_dir() and not (slot / d.scratch.SNAPSHOT).exists()
        if fault:
            assert not file.exists() and len(steps) <= 6

    receipt = d.p.read_pin(file, d.sha(file))
    d.ev.validate(receipt, pins, ADDRESSES)
    assert steps == [("baseline", i) for i in (1, 2, 2)] + [
        (mode, i) for i in (1, 2, 2, *range(3, 121))
    ]
    assert receipt["row_casts"] == [484] * 8


@pytest.mark.parametrize("mode", d.MODES)
def test_lifecycle_rehearsal(tmp_path, monkeypatch, mode):
    with torch.random.fork_rng(devices=[]):
        simulate(tmp_path, monkeypatch, mode, None)


@pytest.mark.parametrize(
    "fault,msg",
    [
        ("space", "insufficient scratch"),
        ("route", "route changed"),
        ("replay", "self-replay"),
        ("match", "prerequisite model"),
    ],
)
def test_abort_before_measurement(tmp_path, monkeypatch, fault, msg):
    with torch.random.fork_rng(devices=[]), pytest.raises(ValueError, match=msg):
        simulate(tmp_path, monkeypatch, "saved", fault)


def test_offline_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(d, "source", lambda _: PINS)
    monkeypatch.setattr(fixture, "addresses", lambda: ADDRESSES)
    rows = [example("native"), example("saved", 1)]
    paths = [tmp_path / "a", tmp_path / "b"]
    hashes = [d.scratch.publish(file, v) for file, v in zip(paths, rows, strict=True)]
    permits = [c.digest(v["permit"]) for v in rows]
    args = [
        "route_profile",
        "review",
        "--release-sha256",
        PINS["release"],
        "--path",
        *map(str, paths),
        "--sha256",
        *hashes,
        "--permit-sha256",
        *permits,
    ]
    monkeypatch.setattr(sys, "argv", args)
    __main__.main()
    reviewed = json.loads(capsys.readouterr().out)
    assert reviewed["receipt_sha256"] == hashes and reviewed["permit_sha256"] == permits
    assert reviewed["results"]["version"] == d.ev.VERSION
    args[-1] = c.digest("different")
    with pytest.raises(ValueError, match="permit"):
        __main__.main()
    args[-1] = permits[-1]
    paths[0].write_bytes(paths[0].read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        __main__.main()

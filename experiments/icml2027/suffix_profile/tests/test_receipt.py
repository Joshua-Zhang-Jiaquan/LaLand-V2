"""Full four-study, eight-worker private replay from numerical fixtures only."""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from context_dev import archive
from evaluation.long_context import digest
from suffix_profile import __main__ as worker, capture, estimates, protocol as p, receipt, replay

PINS = [digest(["synthetic-checkpoint", i]) for i in range(4)]
HW = dict(
    device="H100 synthetic",
    precision="bf16",
    torch="synthetic",
    cuda="0.0",
    nccl="(0, 0, 0)",
    allocator="native",
    total=80 * 2**30,
    compute=[9, 0],
)


def fabricated(i, rank, source):
    trace = np.zeros(capture.SHAPE, dtype=capture.TRACE)
    trace["masked"] = 4.0
    trace["ce"] = 5.0
    trace["ce"][..., ::32] = 4.0
    trace["correct"][..., ::2] = 1
    if rank == 0:
        # One loss drift, a wrong-to-right and a wrong-to-wrong argmax change.
        trace["ce"][0, 0, 1, 0, 1] += 0.5
        trace["correct"][0, 0, 1, 0, 1] = 1
        trace["changed"][0, 0, 1, 0, [1, 3]] = 1
    ce = trace["ce"]
    correct = trace["correct"]
    fields = np.stack(
        (
            ce.mean(-1),
            ce[..., ::32].mean(-1),
            correct.mean(-1),
            correct[..., ::32].mean(-1),
            trace["masked"].mean(-1),
            np.full(ce.shape[:-1], 0.4),
        ),
        axis=-1,
    )
    scores = [
        [
            [
                [dict(zip(p.FIELDS, row.tolist(), strict=True)) for row in methods]
                for methods in batch
            ]
            for batch in length
        ]
        for length in fields
    ]
    times = []
    for length in range(2):
        calls = []
        for rep, b, k in p.trials(i, length, rank):
            row = deepcopy(scores[length][b][k])
            if rank == 0 and rep == 4 and k == 2 and b == 0:
                row[0]["nll"] += 0.125
            elapsed = (16_000_000 + rank * 160_000) // (k + 1) if rep >= 0 else 20_000_000
            calls.append(
                dict(
                    order=[rep, b, k],
                    elapsed_ns=elapsed,
                    scores=row,
                    allocated_before=500,
                    allocated_peak=1000 + k,
                    reserved_peak=2000,
                    board_before=3000,
                    board_after=3000,
                )
            )
        times.append(calls)
    meta = dict(
        version=p.VERSION,
        source=source,
        panel=p.PANEL,
        tokenizer=p.TOKENIZER,
        rank=rank,
        identity=p.identity(i, PINS[i]),
        sidecar=digest(["synthetic-side", i]),
        world=8,
        hardware=HW,
        documents=[
            dict(
                slot=slot, **{key: digest([rank, j, key]) for key in ("source", "short", "suffix")}
            )
            for j, slot in enumerate(p.slots(rank))
        ],
        accuracy=scores,
        timings=times,
    )
    return meta, trace


def test_whole_replay_and_integrity(tmp_path):
    out = tmp_path / "private"
    out.mkdir()
    source = p.source_id()
    files = {}
    for i in range(4):
        for rank in range(8):
            meta, trace = fabricated(i, rank, source)
            files[receipt._stem(i, rank)] = receipt.save_rank(out, i, rank, meta, trace)
    pin = receipt.finish(out, PINS, files, 128.0, source)
    report = receipt.verify(out, pin, PINS)
    assert report["split"] == "development" and report["diagnostic_only"]
    assert report["world"] == 8 and report["seed"] == 42
    assert report["documents"] == 256 and report["timing_documents_per_length"] == 64
    assert [s["arm"] for s in report["studies"]] == list(p.ARMS)
    assert report["checkpoint_roster"] == digest(PINS)
    for study in report["studies"]:
        short, full = study["lengths"]
        assert short["length"] == 4096 and full["length"] == 16384
        changed = short["accuracy"][1]
        assert changed["tokens"] == 65536 and changed["ce"]["unequal"] == 1
        assert changed["ce"]["absolute"]["max"] == 0.5 and changed["top1_changes"] == 2
        assert changed["correct_to_wrong"] == 0 and changed["wrong_to_correct"] == 1
        assert changed["first_top1_changes"] == 0 and changed["masked"]["unequal"] == 0
        assert changed["per_domain_nll_delta"]["english"] == 0.5 / (64 * 256)
        assert full["accuracy"][1]["ce"]["unequal"] == 0
        timing = full["timing"]
        assert timing[0]["rank_calls"] == 320 and timing[0]["timed_node_calls"] == 40
        assert timing[0]["node_slowest_rank_ms"]["p50"] == pytest.approx(17.12)
        assert timing[1]["paired_speedup"]["p50"] == 2
        assert timing[2]["repeat_mismatches_including_warmup"] == 1
        assert timing[2]["max_repeat_drift"]["nll"] == 0.125
        assert timing[-1]["peak_bytes_including_warmup"]["allocated_peak"] == 1004
    text = json.dumps(report)
    for key in (
        "short",
        "suffix_id",
        "documents_private",
        "predictions",
        "targets",
        "sidecar",
        "rank",
        "token_ids",
    ):
        assert f'"{key}"' not in text
    assert not any(pin_ in text for pin_ in PINS)
    dest = tmp_path / "review.json"
    replay.main(["--out", str(out), "--receipt", pin, "--sha256", *PINS, "--dest", str(dest)])
    assert json.loads(dest.read_bytes()) == report
    with pytest.raises(ValueError):
        receipt.verify(out, pin, PINS[::-1])
    extra = out / "untracked"
    extra.touch()
    with pytest.raises(ValueError):
        receipt.verify(out, pin, PINS)
    extra.unlink()
    first = out / (receipt._stem(0, 0) + ".bin")
    raw = first.read_bytes()
    first.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError, match="token trace"):
        receipt.verify(out, pin, PINS)
    first.write_bytes(raw)
    record = archive.read(out / "complete.json", pin)
    report["studies"][0]["lengths"][0]["timing"][0]["paired_speedup"]["max"] = 999.0
    (out / "aggregate.json").unlink()
    record["aggregate"] = archive.save(out / "aggregate.json", report)
    (out / "complete.json").unlink()
    pin2 = archive.save(out / "complete.json", record)
    with pytest.raises(ValueError, match="aggregate"):
        receipt.verify(out, pin2, PINS)


@pytest.mark.parametrize(
    "edit", ["negative", "bad_flip", "native_flip", "nan", "changed_loss", "accuracy", "missing"]
)
def test_token_consistency(edit):
    record, trace = fabricated(0, 0, "synthetic")
    if edit == "negative":
        trace["ce"][0, 0, 1, 0, 1] = -1
    elif edit == "bad_flip":
        trace["changed"][0, 0, 1, 0, 1] = 0
    elif edit == "native_flip":
        trace["changed"][0, 0, 0, 0, 9] = 1
    elif edit == "nan":
        trace["masked"][1, 1, 1, 1, 1] = np.nan
    elif edit == "changed_loss":
        record["accuracy"][0][0][0][0]["first"] += 1.0
    elif edit == "accuracy":
        record["accuracy"][0][0][0][0]["accuracy"] = 0.1
    else:
        trace = trace[:, 1:]
    with pytest.raises(ValueError):
        estimates.validate_trace(record, trace)


@pytest.mark.parametrize(
    "edit", ["order", "elapsed", "allocator", "missing", "capacity", "invalid_score"]
)
def test_malformed_timing(edit):
    record, trace = fabricated(0, 0, "synthetic")
    rows = estimates.validate_trace(record, trace)
    calls = record["timings"][0]
    if edit == "order":
        calls[2], calls[3] = calls[3], calls[2]
    elif edit == "elapsed":
        calls[0]["elapsed_ns"] = 0
    elif edit == "allocator":
        calls[-1]["reserved_peak"] = p.CAP + 1
    elif edit == "missing":
        calls.pop()
    elif edit == "capacity":
        calls[-3]["board_before"] = HW["total"] + 1
    else:
        calls[0]["scores"][1]["nll"] = np.nan
    with pytest.raises(ValueError):
        estimates._clock_records(calls, 0, 0, 0, HW["total"], rows[0])


def test_timing_boundaries(monkeypatch):
    events = []
    clock = iter((100, 140))
    monkeypatch.setattr(
        worker.time, "perf_counter_ns", lambda: events.append("timer") or next(clock)
    )
    monkeypatch.setattr(worker.torch.cuda, "memory_allocated", lambda d: 10)
    monkeypatch.setattr(worker.torch.cuda, "max_memory_allocated", lambda d: 20)
    monkeypatch.setattr(worker.torch.cuda, "max_memory_reserved", lambda d: 32)
    monkeypatch.setattr(
        worker.torch.cuda, "reset_peak_memory_stats", lambda d: events.append("reset")
    )
    monkeypatch.setattr(worker.torch.cuda, "mem_get_info", lambda d: (500, 1000))
    monkeypatch.setattr(worker.torch.cuda, "synchronize", lambda d: events.append("sync"))
    monkeypatch.setattr(capture, "call", lambda m, x, w: events.append(w) or [])
    guard = SimpleNamespace(device=None, ready=lambda: events.append("barrier"))
    result = worker._timed(None, None, 16, guard)
    assert events == ["reset", "barrier", "timer", 16, "sync", "timer"]
    assert result["elapsed_ns"] == 40 and result["allocated_peak"] == 20


def test_collective_cutoff_keeps_failure_private(monkeypatch, tmp_path):
    assert worker.cutoff(1000, None) == 6280
    assert worker.cutoff(1000, "5000") == 5000
    with pytest.raises(ValueError):
        worker.cutoff(1000, "inf")
    monkeypatch.setattr(worker.time, "time", lambda: 2000.0)
    monkeypatch.setattr(worker.torch.cuda, "synchronize", lambda d: None)
    guard = worker.Guard(torch.device("cpu"), 3000)
    monkeypatch.setattr(worker.dist, "all_reduce", lambda x, op: x.fill_(1))
    with pytest.raises(worker.Deadline):
        guard.ready()
    state = dict(method=31, length=16384, phase="timed")
    worker._failure(SimpleNamespace(out=tmp_path), 3, state, torch.cuda.OutOfMemoryError("secret"))
    failed = (tmp_path / "failed-03.json").read_text()
    assert "secret" not in failed and json.loads(failed)["reason"] == "cuda_out_of_memory"
    assert not (tmp_path / "complete.json").exists()


def test_rank_worker_uses_exact_panel_suffix_and_timing_batches(monkeypatch):
    rank = 3
    model = SimpleNamespace(bos=torch.zeros(1))
    # The extra tail is out of scope. Mark it so an accidental shift is observable.
    docs = [
        np.stack([np.full(16384, slot, dtype="<u4") for slot in p.slots(rank)[2 * j : 2 * j + 2]])
        for j in range(p.BATCHES)
    ]
    commitments = p.commitments(docs, rank)
    assert [d["slot"] for d in commitments] == p.slots(rank)
    calls = []

    def mock_capture(model, x, on_method):
        calls.append(("accuracy", x.size(1), int(x[0, 0])))
        for m in p.METHODS:
            on_method(m)
        return [], np.zeros(capture.SHAPE[2:], dtype=capture.TRACE)

    def mock_time(model, x, m, guard):
        calls.append((m, x.size(1), int(x[0, 0])))
        return dict(elapsed_ns=1)

    monkeypatch.setattr(capture, "batch", mock_capture)
    monkeypatch.setattr(worker, "_timed", mock_time)
    state = {}
    guard = SimpleNamespace(ready=lambda: None)
    results, timings, trace = worker._measure(model, docs, 1, rank, guard, state)
    assert trace.shape == capture.SHAPE and len(results) == 2
    expected = []
    for l, n in enumerate(p.LENGTHS):
        expected.extend(("accuracy", n, slot) for slot in p.slots(rank)[::2])
        expected.extend((p.METHODS[k], n, p.slots(rank)[2 * b]) for _, b, k in p.trials(1, l, rank))
        assert [tuple(r["order"]) for r in timings[l]] == list(p.trials(1, l, rank))
    assert expected == calls


def test_gpu_setup_and_one_rank_deadline_mock(monkeypatch):
    # Intercept every device API. No driver or accelerator access occurs.
    events = []
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(torch.cuda, "set_device", lambda rank: events.append(rank))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda rank: "NVIDIA H100 80GB HBM3")
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.cuda.nccl, "version", lambda: (2, 24, 0))
    monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda rank: SimpleNamespace(total_memory=80 * 2**30)
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda rank: (9, 0))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda f, r: events.append((f, r))
    )
    monkeypatch.setattr(torch.cuda, "manual_seed", lambda s: events.append(s))
    device, hw = worker._node(0)
    assert device.index == 0 and hw["allocator"] == "native"
    assert events == [0, (70 / 80, 0), 42]
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    with pytest.raises(ValueError):
        worker._node(0)


def test_failed_width_is_recorded_without_retry(monkeypatch):
    rank = 2
    state = {}
    calls = []
    guard = SimpleNamespace(ready=lambda: None)
    model = SimpleNamespace(bos=torch.zeros(1))
    docs = [np.ones((2, 16384), dtype="<u4") for _ in range(16)]

    def fail(model, x, method, suffix):
        calls.append(method)
        raise torch.cuda.OutOfMemoryError("mock")

    monkeypatch.setattr(capture, "observe", fail)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        worker._measure(model, docs, 1, rank, guard, state)
    assert calls == ["native"]
    assert state["method"] == "native" and state["phase"] == "parity" and state["length"] == 4096

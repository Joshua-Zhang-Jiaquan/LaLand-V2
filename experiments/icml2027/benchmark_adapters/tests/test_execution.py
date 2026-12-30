"""Artificial prompts and resource counters. Never load an external model or case."""

from copy import deepcopy
from dataclasses import replace
from io import BytesIO

import pytest
import torch

from architecture import config, network
from benchmark_adapters import compare, execution as run
from benchmark_adapters.reference import predict_reference
from benchmark_adapters.render import canonical, digest
from controls import config as controls, network as base
from evaluation import benchmark
from .test_compare import official_packet
from .test_reference import invocation, ToyReference


def internal(kw):
    return {
        "identity": dict(track="base", checkpoint="c" * 64),
        **{k: v for k, v in kw.items() if k != "snapshot"},
    }


def grade(pred, kw, req, targets, full=3):
    packet = official_packet(pred)
    for row in packet["items"][:full]:
        row["credit"] = 1.0
    receipt = canonical(packet)
    return compare.grade_cell(
        pred,
        **{k: kw[k] for k in ("registry", "trusted_sha256", "variant", "prepared")},
        requests=BytesIO(req),
        targets=BytesIO(targets),
        official_bytes=receipt,
        official_sha256=digest(receipt),
    )


def small(kind="ar"):
    torch.manual_seed(118)
    if kind == "window":
        return base.Control(controls.preset("tiny", family="window", text_vocab=64)).eval()
    cfg = config.preset(
        "tiny",
        decoder=kind,
        hierarchy=(kind != "ar"),
        text_vocab=64,
        retrieval="lexical",
        supervision="none",
        refinement="deterministic",
        rounds=2,
        copy_dim=64,
    )
    return network.Model(cfg).eval()


@pytest.mark.parametrize("name", ["arc_easy", "babilong"])
@pytest.mark.parametrize("kind", ["diffusion", "ar", "window"])
def test_exact_predictions_legacy_parity_and_grading(name, kind):
    kw, raw, keys = invocation(name)
    m = small(kind)
    result = run.predict_candidate(m, **internal(kw))
    assert result["fixture"] and result["gpus"] == 0 and result["timing_scope"] == run.SCOPE
    enc = kw["encoder"]
    spec = result["pin"]
    previous = []
    slots = []
    for rows in benchmark._batches(BytesIO(raw), spec, enc.tokenizer, kw["batch"]):
        items, timing = benchmark._predict_batch(m, enc.tokenizer, spec, rows, enc.eos)
        previous.extend(items)
        slots.append(timing["scheduled_slots"])
    assert result["predictions"] == sorted(previous, key=lambda x: x["id"])
    assert slots == [t["scheduled_slots"] for t in result["timings"]]
    assert [t["batch"] for t in result["timings"]] == [8, 1]
    for t in result["timings"]:
        assert (t["ttft"] is None) == (name == "arc_easy")
    checked = grade(result, kw, raw, keys)
    assert checked["full_credit"] == 3 and checked["timing"]["gpu_seconds_per_request"] is None


def test_same_clock_includes_input_and_output_on_both_paths(monkeypatch):
    kw, _, _ = invocation("babilong")
    m = small()
    events = []

    def clock(devices):
        assert all(d.type == "cpu" for d in devices)
        events.append("clock")
        return float(len(events))

    def decode(tokens, *, skip_special_tokens):
        events.append("decode")
        return "hidden" if tokens else ""

    def generate(*args, **kwargs):
        events.append("generate")
        return [[1, 0] for _ in args[0]]

    old_tensor = torch.tensor

    def tensor(*args, **kwargs):
        if "device" in kwargs:
            events.append("input")
        return old_tensor(*args, **kwargs)

    monkeypatch.setattr(run, "clock", clock)
    monkeypatch.setattr(kw["encoder"].tokenizer, "decode", decode)
    ref = ToyReference()
    monkeypatch.setattr(ref, "generate", generate)
    r = predict_reference(ref, **kw)
    assert events == ["clock", "generate"] + ["decode"] * 8 + [
        "clock",
        "clock",
        "generate",
        "decode",
        "clock",
    ]
    assert [t["seconds"] for t in r["timings"]] == [10, 3]
    events.clear()
    monkeypatch.setattr(torch, "tensor", tensor)
    result = run.predict_candidate(m, **internal(kw))
    # Candidate TTFT also reads the clock after receiving its first block.
    assert events[:2] == ["clock", "input"] and events[-2:] == ["decode", "clock"]
    assert [e for e in events if e != "input"] == (
        ["clock", "clock"] + ["decode"] * 8 + ["clock", "clock", "clock", "decode", "clock"]
    )
    assert result["timing_scope"] == r["timing_scope"]
    assert all(0 < t["ttft"] < t["seconds"] for t in result["timings"])


def test_release_and_mode_before_inputs():
    kw, _, _ = invocation("arc_easy")
    x = internal(kw)
    m = small()
    for patch in [
        dict(trusted_sha256="1" * 64),
        dict(batch=True),
        dict(fixture=1),
        dict(fixture=False),
        dict(encoder=replace(kw["encoder"], text_vocab=65)),
    ]:
        with pytest.raises(ValueError):
            run.predict_candidate(m, **dict(x, **patch))
        assert kw["stream"].tell() == 0
    m.train()
    with pytest.raises(ValueError):
        run.predict_candidate(m, **x)


def test_multidevice_official_cost_and_missing_clock():
    kw, raw, keys = invocation("babilong")
    r = predict_reference(ToyReference(), **kw)
    # Simulated clock and GPU count solely for testing the arithmetic.
    r.update(device="synthetic-H100", gpus=3, fixture=False)
    for cell, sec in zip(r["timings"], [0.5, 1.0], strict=True):
        cell["seconds"] = sec
    timing = grade(r, kw, raw, keys)["timing"]
    assert timing["gpu_seconds_per_request"] == 0.5
    assert timing["gpu_seconds_per_full_credit"] == 1.5
    assert grade(r, kw, raw, keys, full=0)["timing"]["gpu_seconds_per_full_credit"] is None
    for k in ("timing_scope", "gpus", "fixture"):
        incomplete = deepcopy(r)
        del incomplete[k]
        with pytest.raises(ValueError):
            grade(incomplete, kw, raw, keys)
    for patch in [dict(gpus=0), dict(gpus=True), dict(gpus=33), dict(timing_scope="model-only")]:
        with pytest.raises(ValueError):
            grade(dict(r, **patch), kw, raw, keys)
    for bad in (0, False, -1):
        changed = deepcopy(r)
        changed["timings"][0]["seconds"] = bad
        with pytest.raises(ValueError):
            grade(changed, kw, raw, keys)


def test_reconstruct_reviewed_tokenizer_and_reject_drift():
    from evaluation.tests.test_benchmark import tokenizer_bytes

    raw = tokenizer_bytes()
    kw, _, _ = invocation("arc_easy")
    enc = replace(kw["encoder"], tokenizer_sha256=digest(raw))
    checked = run.verified_encoder(enc, False, raw)
    assert checked.tokenizer is not enc.tokenizer
    assert checked.tokens("query A") == [0, 1]
    for changed in (None, raw + b" "):
        with pytest.raises(ValueError):
            run.verified_encoder(enc, False, changed)


def test_wrong_tokenizer_bytes_stop_before_request():
    kw, _, _ = invocation("arc_easy")
    for fn, model, args in (
        (predict_reference, ToyReference(), kw),
        (run.predict_candidate, small(), internal(kw)),
    ):
        with pytest.raises(ValueError, match="digest"):
            fn(model, **args, tokenizer_bytes=b"arbitrary")
        assert kw["stream"].tell() == 0

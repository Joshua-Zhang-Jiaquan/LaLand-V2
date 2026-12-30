"""Generated CPU tensors, a deterministic stand-in and the original serving loop."""

from copy import deepcopy
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch

from claim_audit import cost, protocol as p
from claim_audit.tests.synthetic import HARDWARE, meter
from claim_capture import serving as witness
from confirmation_training.binding import bind
from evaluation import serving
from evaluation.long_context import digest

CP = "a" * 64
N = p.GRID[0][0]
SEED = 2**32 - 2


class Layer(NamedTuple):
    keys: torch.Tensor
    values: torch.Tensor
    partial_k: object = None
    partial_v: object = None


class State(NamedTuple):
    layers: tuple
    length: int
    index: object = None


class Toy:
    """Exercise the real controls meter without loading a network or weights."""

    training = False
    cfg = SimpleNamespace(family="dense", decoder="ar", text_vocab=p.TEXT_VOCAB, max_seq=N)

    def __init__(self, fault=None):
        self.bos = torch.zeros(1)
        self.events = []
        self.fault = fault

    def hidden_causal(self, ids, state, *, diagnostics):
        assert torch.is_inference_mode_enabled()
        self.events.append((ids.size(1), bool(diagnostics and diagnostics.get("_metered"))))
        kv = ids[:, -1:].clone()
        end = (state.length if state else 0) + ids.size(1)
        return None, State((Layer(kv, kv),), end)

    def commit(self, ids, state=None, *, seeds, diagnostics=None):
        return self.hidden_causal(ids, state, diagnostics=diagnostics)[1]

    def predict(self, state, *, seed, prefix, generate, return_state, diagnostics):
        assert generate and return_state and not prefix.numel()
        y = torch.tensor([s % 997 for s in seed])[:, None] + torch.arange(32)
        if (self.fault == "meter" and self.events[-1][1]) or (
            self.fault == "repeat" and self.events.count((N, False)) > 1
        ):
            y += 1
        next_state = self.commit(y, state, seeds=seed)
        return self.bos, y, None, self.bos, next_state


def fixture(batch=1, width=5):
    full = torch.zeros(batch, N, dtype=torch.long)
    expected = [
        [(SEED + (i + j // 32) * 1000003) % 2**32 % 997 + j % 32 for j in range(p.LIMIT)]
        for i in range(batch)
    ]
    target = [row[:width] for row in expected]
    target[0][-1] += 1  # Last token matters. A one-row batch has no correct prefix.
    spec = dict(
        batch=batch,
        width=width,
        span=N,
        warmups=1,
        repeats=1,
        seed=SEED,
        full=serving._tensor_identity(full),
        target=serving._tensor_identity(torch.tensor(target, dtype=torch.long)),
    )
    return full, expected, target, spec


@pytest.mark.parametrize("batch,width", [(1, 1), (8, 256)])
def test_unmodified_native_measurement_and_separate_grading(batch, width):
    full, expected, target, spec = fixture(batch, width)
    args = dict(checkpoint=CP, spec=spec)
    m = Toy()
    original = serving.measure, serving.measure.__wrapped__, serving._meter
    raw, output = witness.capture(m, full, **args)
    assert output == expected
    assert m.events == [(n, False) for n in [N, N - p.LIMIT, *([32] * 8)]] * 2 + [
        (n, True) for n in [N - p.LIMIT, *([32] * 8)]
    ]
    assert (serving.measure, serving.measure.__wrapped__, serving._meter) == original
    before = deepcopy((raw, output, args, target))
    assert witness.validate_blind(raw, output, **args) is None
    scored = witness.grade(raw, output, target, **args)
    assert before == (raw, output, args, target) and not full.count_nonzero()
    assert scored["workload"] == p.workload(spec) != raw["workload"]
    assert scored["samples"] == raw["samples"] and scored["samples"] is not raw["samples"]
    assert scored["meter"] == raw["meter"] and scored["meter"] is not raw["meter"]
    for cell, references, correct in ((raw, None, None), (scored, torch.tensor(target), batch - 1)):
        native = serving.measure(
            Toy(), full, checkpoint=CP, seed=SEED, repeats=1, references=references
        )
        # Independent native invocations have their own clocks and process high-water mark.
        for key in native.keys() - {"samples", "summary", "process_peak_rss_bytes"}:
            assert cell[key] == native[key]
        assert (
            cell["summary"]["correct_per_batch"]
            == native["summary"]["correct_per_batch"]
            == correct
        )
        assert cell["summary"] == serving.summary(raw["samples"], batch, p.LIMIT, correct, False)
    costs = {CP: {scored["workload"]: (scored, spec)}}
    cost.check_outputs(costs, {CP: {scored["workload"]: output}})


def test_offline_accelerator_schema_fixture():
    # Invented platform and peaks only for exercising the existing claim-audit schema.
    full, _, target, spec = fixture(batch=8)
    args = dict(checkpoint=CP, spec=spec)
    c, output = witness.capture(Toy(), full, **args)
    c.update(
        hardware=HARDWARE.copy(),
        meter=meter(8 * N),
        peak_allocated_bytes=120000,
        peak_reserved_bytes=180000,
        process_peak_rss_bytes=320000,
        summary=serving.summary(c["samples"], 8, p.LIMIT, None, True),
    )
    scored = witness.grade(c, output, target, **args)
    intent = dict(hardware=digest(HARDWARE), fixture=True)
    cost._cell(scored, CP, spec, intent, routed=True)
    key = p.workload(spec)
    checked = cost.grade({CP: {key: (scored, spec)}}, {CP: {key: output}}, {key: target})
    assert checked[CP][N, 8]["correct_per_batch"] == 7
    assert (
        checked[CP][N, 8]["gpu_seconds_per_correct"] == scored["summary"]["gpu_seconds_per_correct"]
    )


def test_fails_before_forward_on_uncommitted_inputs():
    full, _, target, spec = fixture()
    m = Toy()
    for kwargs in (dict(target=target), dict(references=target)):
        with pytest.raises(TypeError):
            witness.capture(m, full, checkpoint=CP, spec=spec, **kwargs)
    for x, cp, s in (
        (full, "invalid", spec),
        (full, CP, dict(spec, answers=target)),
        (full, CP, dict(spec, target=target)),
        (full, CP, dict(spec, width=0)),
        (full, CP, dict(spec, repeats=True)),
        (full, CP, dict(spec, batch=8)),
        (full + 1, CP, spec),
        (full.int(), CP, spec),
        (full[:, :-1], CP, spec),
    ):
        with pytest.raises(ValueError):
            witness.capture(m, x, checkpoint=cp, spec=s)
    with pytest.raises(ValueError, match="source"):
        bind(witness._source, _SHA256="0" * 64)()
    assert not m.events


@pytest.mark.parametrize(
    "fault,why", [("meter", "instrumented replay"), ("repeat", "nondeterministic")]
)
def test_replay_failure(fault, why):
    full, _, _, spec = fixture()
    with pytest.raises(ValueError, match=why):
        witness.capture(Toy(fault), full, checkpoint=CP, spec=spec)
    assert serving._meter is witness._METER


def test_blind_record_and_reviewer_mutations():
    full, _, target, spec = fixture()
    args = dict(checkpoint=CP, spec=spec)
    raw, out = witness.capture(Toy(), full, **args)
    for changes in (
        dict(workload=p.workload(spec)),
        dict(span=N + 1),
        dict(batch=True),
        dict(output_tokens=255),
        dict(request_tokens=N),
        dict(warmups=2),
        dict(repeats=2),
        dict(checkpoint="b" * 64),
        dict(samples=[]),
        dict(samples=[dict(raw["samples"][0], generation_seconds=0)]),
        dict(meter={}),
        dict(process_peak_rss_bytes=-1),
        dict(peak_reserved_bytes=3),
        dict(summary=dict(raw["summary"], correct_per_batch=0)),
        dict(output_sha256=CP),
        dict(target=target),
    ):
        with pytest.raises(ValueError):
            witness.validate_blind(dict(raw, **changes), out, **args)
    for altered in (dict(spec, full=CP), dict(spec, seed=1)):
        with pytest.raises(ValueError):
            witness.validate_blind(raw, out, checkpoint=CP, spec=altered)
    changed = deepcopy(out)
    changed[0][-1] += 1
    for bad in (out[0], [], [out[0][1:]], changed, [[True] * p.LIMIT]):
        with pytest.raises(ValueError):
            witness.validate_blind(raw, bad, **args)
    for bad in (target[0], [], [target[0][1:]], [out[0][: spec["width"]]], [[-1] * spec["width"]]):
        with pytest.raises(ValueError):
            witness.grade(raw, out, bad, **args)
    scored = witness.grade(raw, out, target, **args)
    with pytest.raises(ValueError):
        witness.grade(scored, out, target, **args)

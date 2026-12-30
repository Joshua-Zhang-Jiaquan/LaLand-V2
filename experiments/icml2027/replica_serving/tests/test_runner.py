"""Synthetic, one-thread replay through the same phase boundaries and counters."""

from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pytest
import torch

from architecture.config import preset as research
from architecture.network import Model
from controls import Control, preset
from replica_serving import runner as r
from replica_serving.layout import order, NEW_IDS


def test_published_cpu_receipt():
    raw = Path(__file__).resolve().parents[1].joinpath("evidence.json").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "8f0b9f436974776da4be4c0bc38a2d0d344271347442ee5a272c0c0f9851551f"
    )
    data = json.loads(raw)
    assert not data["hardware_qualified"] and data["span"] == 512 and data["new_ids"] == 256
    cells = data["cells"]
    assert len(cells) == 12
    assert [(c["family"], c["precision"], c["batch"]) for c in cells] == [
        (a, b, c) for a in ("dense", "sparse", "hybrid") for b in ("fp32", "bf16") for c in (1, 8)
    ]
    for c in cells:
        local = 1 if c["batch"] == 1 else 2
        per_id = 2 * 2 * 2 * 8 * local * (4 if c["precision"] == "fp32" else 2)
        assert c["partitions"] * local == c["batch"]
        assert (
            c["matched_shape_ids"] == 256 * c["batch"] and c["matched_shape_native_and_meter_equal"]
        )
        assert c["per_partition_kv_bytes"] == 512 * per_id
        assert c["per_partition_peak_kv_bytes"] == per_id * (512 if c["family"] == "dense" else 543)
        assert c["monolithic_ids_different"] == c["monolithic_rows_different"] == 0
        assert c["monolithic_sha256"] == c["assembled_sha256"]
    assert sum(c["matched_shape_ids"] for c in cells) == 13824


def test_bad_hardware_and_mutations():
    m = Control(preset("tiny", "hybrid")).eval()
    with pytest.raises(ValueError, match="accelerator"):
        r._hardware([m], order(1))
    with pytest.raises(ValueError, match="replica count"):
        r._hardware([m], order(8))
    child = deepcopy(m)
    assert r.identity(child) == r.identity(m)
    with torch.no_grad():
        child.hash_planes.flatten()[0].add_(1)
    assert r.identity(child) != r.identity(m)
    with pytest.raises(ValueError, match="evaluation replica"):
        r.identity(m.train())


def test_synthetic_clock_and_reordered_returns():
    calls = []
    parts = order(8)

    def fanout(op):
        calls.append(op)
        if op == "decode":
            return [((p, [[i] * 256 for i in p.rows]), float(7 + p.rank)) for p in reversed(parts)]

    readers = [
        iter([10.0, 11.0]).__next__,
        None,
        iter([1.0, 0.0]).__next__,
        iter([0.0, 2.0]).__next__,
    ]
    answers, times = r._trial(
        fanout, readers, batch=8, seed=42, vocab=8, clock=iter([0.0, 2.0, 3.0, 6.0, 11.0]).__next__
    )
    assert times == dict(
        full_seconds=2.0,
        prompt_seconds=3.0,
        request_seconds=8.0,
        first_seconds=[4.0, 5.0, 6.0, 7.0],
        joules=[1.0, None, None, 2.0],
    )
    assert calls == ["full", "prompt", "decode"]
    assert answers == [[i] * NEW_IDS for i in range(8)]
    with pytest.raises(ValueError, match="first return"):
        r._trial(
            fanout,
            [None] * 4,
            batch=8,
            seed=42,
            vocab=8,
            clock=iter([0.0, 2.0, 3.0, 7.0, 11.0]).__next__,
        )


@pytest.mark.parametrize("kind", ("dense", "sparse", "hybrid", "linear", "window", "research"))
def test_rank_sequence_and_meter(kind):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(19)
        if kind == "research":
            m = Model(
                research(
                    "tiny",
                    refinement="deterministic",
                    rounds=2,
                    retrieval="lexical",
                    supervision="none",
                )
            ).eval()
        else:
            m = Control(preset("tiny", kind, layers=1)).eval()
        ids = torch.randint(m.cfg.text_vocab, (1, 288))
    worker = r._Rank(m, order(1)[0], ids)
    with pytest.raises(ValueError, match="unpaired"):
        worker.step("decode")

    def invoke(phase):
        return [worker.step(phase)]

    answers, times = r._trial(invoke, [None], batch=1, seed=42, vocab=m.cfg.text_vocab)
    assert times["request_seconds"] >= times["first_seconds"][0] > times["prompt_seconds"] > 0
    (part, rows), log = worker.step("meter")
    assert answers == rows and part == order(1)[0] and log
    assert worker.ctx is None


def test_pinned_owner_across_phases():
    base = Control(preset("tiny", "dense", layers=1)).eval()
    with ExitStack() as stack:
        issue = r._pools(stack, [base], order(1), torch.zeros((1, 288), dtype=torch.long))
        issue("full")
        issue("prompt")
        with pytest.raises(ValueError, match="unpaired"):
            issue("prompt")
        (((_, answers), _),) = issue("decode")
        assert len(answers[0]) == NEW_IDS


def test_cpu_simulation_of_complete_protocol(monkeypatch):
    """Use real inference and a one-rank synthetic inventory, with no CUDA API calls."""
    from types import SimpleNamespace
    from contextlib import nullcontext

    fake = SimpleNamespace(
        reset_peak_memory_stats=lambda _: None,
        max_memory_allocated=lambda _: 12,
        max_memory_reserved=lambda _: 34,
    )
    proxy = SimpleNamespace(cuda=fake)
    for field in (
        "__version__",
        "long",
        "Tensor",
        "version",
        "is_inference",
        "float32",
        "bfloat16",
        "uint8",
        "autocast",
    ):
        setattr(proxy, field, getattr(torch, field))
    monkeypatch.setattr(r, "torch", proxy)
    monkeypatch.setattr(r, "SPANS", (288,))
    monkeypatch.setattr(r, "_hardware", lambda m, parts: ([torch.device("cpu")], ("fake",), "cpu"))
    monkeypatch.setattr(r.serving, "_energy", lambda d: nullcontext(None))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(2027)
        base = Model(research("tiny")).eval()
        ids = torch.randint(base.cfg.text_vocab, (1, 288))
    result = r.measure([base], ids, checkpoint="a" * 64, references=ids[:, :4])
    assert result["device_name"] == "cpu" and not result["primary_eligible"]
    assert len(result["samples"]) == 5 and result["warmups"] == 1
    assert result["summary"]["generated_tokens"] == 5 * NEW_IDS
    assert result["summary"]["correct_per_batch"] in (0, 1)
    assert result["summary"]["total_group_joules"] is None
    assert result["peaks"] == [dict(allocated=12, reserved=34)]
    assert "predictions" not in result and "references" not in result

"""Offline replay of the actual Reference.generate caller with a simulated model."""

from dataclasses import replace
from io import BytesIO
import json

import pytest
import torch

from benchmark_adapters.tests.test_reference import invocation
from laland.hl_reference import Reference
from reference_latency import profile as p


class Synthetic(torch.nn.Module):
    def __init__(self, mode="normal"):
        super().__init__()
        self.embedding = torch.nn.Embedding(64, 2)
        self.calls = []
        self.mode = mode

    def get_input_embeddings(self):
        return self.embedding

    def generate(
        self,
        input_ids,
        attention_mask,
        *,
        max_new_tokens,
        do_sample,
        num_beams,
        logits_processor,
        eos_token_id,
        pad_token_id,
        use_cache,
        stopping_criteria=None,
    ):
        assert not do_sample and num_beams == 1 and use_cache
        assert eos_token_id == pad_token_id == 0 and attention_mask.all()
        assert max_new_tokens >= 3
        scores = torch.zeros(len(input_ids), 65)
        processed = logits_processor[0](input_ids, scores)
        assert torch.isneginf(processed[:, -1]).all() and not processed[:, :64].any()
        watch = stopping_criteria is not None
        self.calls.append(watch)
        output = input_ids
        for j, token in enumerate((7, 9, 0)):
            if watch and j == 1 and self.mode == "mismatch":
                token = 12
            y = torch.full((len(input_ids), 1), token, dtype=torch.long)
            if self.mode == "immediate" or self.mode == "mixed" and len(input_ids) > 1:
                y[0, 0] = 0
            if self.mode == "immediate":
                y.zero_()
            output = torch.cat((output, y), dim=1)
            if watch and self.mode != "missing":
                assert len(stopping_criteria) == 1
                off = stopping_criteria[0](output, None)
                assert off.dtype == torch.bool and off.shape == (len(input_ids),) and not off.any()
            if not y.any():
                break
        if self.mode == "first_changed" and watch:
            output[:, input_ids.size(1)] = 10
        return output


def pair(mode="normal", name="babilong"):
    kw, _, _ = invocation(name)
    kw.pop("fixture")
    return Reference(Synthetic(mode), 64), kw


@pytest.mark.parametrize("batch", [1, 8])
@pytest.mark.parametrize("mode", ["normal", "mixed", "immediate"])
def test_release(batch, mode):
    ref, kw = pair(mode)
    kw.update(batch=batch)
    result = p.fixture_profile(ref, **kw)
    expected = 9 if batch == 1 else 2
    assert ref.model.calls == [False, True] * expected
    assert result["requests"] == 9 and result["fixture"] and result["gpus"] == 0
    assert result["charged_passes"] == 2 and result["paired_batch_gpu_seconds"] is None
    assert result["scheduled_slots_per_pass"] == (9 if mode == "immediate" else 27)
    assert not result["eligible_for_serving_gate"]
    assert result["timing_scope"] == p.execution.SCOPE
    assert set(result["groups"]) == ({"1", "8"} if batch == 8 else {"1"})
    assert result["groups"]["1"]["batches"] == (9 if batch == 1 else 1)
    assert result["groups"]["1"]["first_id_seconds"]["p50"] > 0
    text = json.dumps(result, allow_nan=False)
    for field in ("predictions", "tokens", "hidden", "first_id_list", "targets_sha256"):
        assert field not in text


@pytest.mark.parametrize(
    "mode,why",
    [
        ("missing", "first observation"),
        ("first_changed", "first observation"),
        ("mismatch", "changed emitted IDs"),
    ],
)
def test_discrepancy(mode, why):
    ref, kw = pair(mode)
    with pytest.raises(ValueError, match=why):
        p.fixture_profile(ref, **kw)


def test_choice_fails_before_input():
    ref, kw = pair(name="arc_easy")
    with pytest.raises(ValueError, match="text generation"):
        p.fixture_profile(ref, **kw)
    assert kw["stream"].tell() == 0 and not ref.model.calls


def test_unsupported_registry_and_encoder():
    for kind in ("registry", "vocab", "stream", "reference"):
        ref, kw = pair()
        if kind == "registry":
            kw["trusted_sha256"] = "9" * 64
        elif kind == "vocab":
            kw["encoder"] = replace(kw["encoder"], text_vocab=61)
        elif kind == "reference":
            kw["snapshot"] = dict(kw["snapshot"], checkpoint="7" * 64)
        else:
            kw["stream"] = BytesIO(b"")
        with pytest.raises(ValueError):
            p.fixture_profile(ref, **kw)
        assert not ref.model.calls


def test_no_preflight_no_stream(monkeypatch):
    from reference_audit import native

    ref, kw = pair()

    def stop(*args, **kwargs):
        assert kwargs["checkpoints"] == "approved-roster"
        raise ValueError("no snapshot approval")

    monkeypatch.setattr(native, "preflight_native", stop)
    with pytest.raises(ValueError, match="no snapshot"):
        p.native_profile(
            ref,
            intent={},
            reference_dir=None,
            nex_tokenizer=None,
            registered=None,
            upstream=None,
            handoff=None,
            panel={},
            locked=None,
            registry=kw["registry"],
            checkpoints="approved-roster",
            variant_index=0,
            encoder=kw["encoder"],
            stream=kw["stream"],
            batch=1,
        )
    assert not ref.model.calls and kw["stream"].tell() == 0


def test_cpu_is_not_qualified(monkeypatch):
    ref, kw = pair()
    pin = kw.pop("snapshot")
    with pytest.raises(ValueError, match="native reference"):
        p._profile(ref, snapshot_pin=pin, **kw, fixture=False)
    assert not ref.model.calls
    monkeypatch.setattr(p, "DECODER", "3" * 64)
    with pytest.raises(ValueError, match="source"):
        p.fixture_profile(ref, snapshot=pin, **kw)


def test_stopping_check_observes_one_new_id():
    x = torch.ones(2, 3, dtype=torch.long)
    clock_calls = []

    def clock():
        clock_calls.append(True)
        return 123

    for shape in ((2, 5), (1, 4), (2, 3)):
        with pytest.raises(ValueError, match="one new token"):
            p.First(x, 2, clock)(torch.ones(*shape, dtype=torch.long), None)
    hook = p.First(x, 2, clock)
    y = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 7]])
    hook(y, None)
    hook(torch.cat((y, x[:, :1]), dim=-1), None)
    hook.confirm([[0], [7, 1]])
    assert clock_calls == [True] and hook.timestamp == 123
    with pytest.raises(ValueError, match="one new token"):
        hook(torch.ones(2, 6, dtype=torch.long), None)


def test_time_consistency(monkeypatch):
    ref, kw = pair()
    times = iter((0, 1, 2, 3, 5, 4))
    monkeypatch.setattr(p.execution, "clock", lambda devices: next(times))
    with pytest.raises(ValueError, match="invalid first-token time"):
        p.fixture_profile(ref, **kw)


def test_accounting(monkeypatch):
    ref, kw = pair()
    # For each batch these are the outer start, clean interval,
    # observed start, host ID, observed end and outer end.
    times = iter((0, 1, 2, 3, 3.5, 5, 7, 10, 11, 12, 13, 13.125, 15, 17))
    monkeypatch.setattr(p.execution, "clock", lambda devices: next(times))
    result = p.fixture_profile(ref, **kw)
    assert result["groups"]["1"]["first_id_seconds"] == {"p50": 0.125, "p95": 0.125}
    assert result["groups"]["8"]["first_id_seconds"] == {"p50": 0.5, "p95": 0.5}
    assert result["paired_batch_wall_seconds"] == 14


def test_native_passes_snapshot_tokenizer_to_verified_adapter(tmp_path, monkeypatch):
    from reference_audit import native

    ref, kw = pair()
    verified = []
    (tmp_path / "tokenizer.json").write_bytes(b"local-reviewed-tokenizer")
    snapshot = dict(
        model=p.snapshot.MODEL,
        revision=p.snapshot.REVISION,
        checkpoint=p.snapshot.load()["projected_snapshot_sha256"],
    )

    def approve(intent, **args):
        assert args["checkpoints"] == "separate-roster"
        assert args["reference_dir"] == tmp_path
        verified.append(True)
        return (45,), [kw["variant"]], []

    def check_tokenizer(driver, **args):
        assert verified == [True] and args["fixture"] is False
        assert args["tokenizer_bytes"] == b"local-reviewed-tokenizer"
        raise ValueError("before tokenization")

    monkeypatch.setattr(native, "preflight_native", approve)
    monkeypatch.setattr(p.adapter, "predict_reference", check_tokenizer)
    from dataclasses import replace

    kw["encoder"] = replace(
        kw["encoder"], tokenizer_sha256=p.snapshot.REFERENCE, text_vocab=p.snapshot.ASSIGNED
    )
    with pytest.raises(ValueError, match="before tokenization"):
        p.native_profile(
            ref,
            intent={"reference": {"snapshot": snapshot}},
            reference_dir=tmp_path,
            nex_tokenizer=None,
            registered=None,
            upstream=None,
            handoff=None,
            panel={
                "registry": kw["trusted_sha256"],
                "exports": [{p.snapshot.REFERENCE: kw["prepared"]}],
            },
            locked=None,
            registry=kw["registry"],
            checkpoints="separate-roster",
            variant_index=0,
            encoder=kw["encoder"],
            stream=kw["stream"],
            batch=1,
        )
    assert not ref.model.calls and kw["stream"].tell() == 0

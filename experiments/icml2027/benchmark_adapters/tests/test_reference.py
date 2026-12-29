"""CPU-only causal mock. Nothing in this file loads model files or real task items."""

from copy import deepcopy
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch

from benchmark_adapters.protocol import private_credits
from benchmark_adapters.reference import choices, predict_reference, reference_pin
from benchmark_adapters.render import canonical, digest
from .test_render import ENCODER, bundle, example, fixture_registry, variant

SNAPSHOT = {"model": "Qwen/Qwen3.5-35B-A3B-Base", "revision": "a" * 40, "checkpoint": "b" * 64}


class TinyTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=[1 + ord(v) % 59 for v in text])

    def decode(self, tokens, *, skip_special_tokens):
        assert not skip_special_tokens
        return "hidden" if tokens else ""


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.ones(1))
        self.calls = []
        self.fail = False

    def forward(self, input_ids, use_cache, logits_to_keep):
        self.calls.append(input_ids.clone())
        assert not use_cache
        # Highest probability goes to the previous token + 1.
        out = torch.zeros((len(input_ids), logits_to_keep, 66))
        out.scatter_(-1, (input_ids[:, -logits_to_keep:] + 1).unsqueeze(-1), 4)
        out[..., 64:] = torch.nan  # Reserved rows are deliberately unsafe.
        if self.fail:
            out[..., 1] = torch.nan
        return SimpleNamespace(logits=out)


class ToyReference:
    def __init__(self):
        self.model = ToyModel().eval()
        self.device = torch.device("cpu")
        self.text_vocab = 64

    def inputs(self, prompts):
        return {"input_ids": torch.tensor(prompts)}

    def generate(self, prompts, limit, eos, documents, seed):
        return [[7, 9, eos]] * len(prompts)


def test_summed_labels_use_exact_causal_suffix():
    m = ToyReference()
    rows = [dict(prompt=[4, 5], options=[[6, 7], [6, 9]], labels=[" A", " B"])]
    out = choices(m, rows)
    assert out[0]["choice"] == 0
    assert out[0]["nll"][1] - out[0]["nll"][0] == pytest.approx(4)
    assert all(x.tolist() == [[4, 5, 6]] for x in m.model.calls)
    m.model.calls.clear()
    rows[0]["options"] = [[5], [6]]
    out = choices(m, rows)
    assert out[0]["choice"] == 1 and len(m.model.calls) == 1
    m.model.fail = True
    with pytest.raises(ValueError, match="nonfinite"):
        choices(m, rows)


def invocation(name):
    v = variant(name)
    encoder = replace(ENCODER, tokenizer=TinyTokenizer(), text_vocab=64)
    rec, raw, keys = bundle(v, [example(name, i) for i in range(9)], encoder)
    release = fixture_registry(v, rec)
    release["suites"][0]["protocol"].update(
        references={"base": SNAPSHOT}, reference_tokenizer_sha256=encoder.tokenizer_sha256
    )
    b = canonical(release)
    return (
        dict(
            snapshot=SNAPSHOT,
            variant=v,
            prepared=rec,
            registry=b,
            encoder=encoder,
            trusted_sha256=digest(b),
            stream=BytesIO(raw),
            fixture=True,
            batch=8,
        ),
        raw,
        keys,
    )


@pytest.mark.parametrize("name", ["arc_easy", "babilong"])
def test_blind_reference_predictions_and_batch_alignment(name):
    kw, raw, keys = invocation(name)
    a = predict_reference(ToyReference(), **kw)
    b = predict_reference(ToyReference(), **dict(kw, batch=1))
    assert a["predictions"] == b["predictions"]
    assert a["gpus"] == 0 and a["fixture"] is True
    assert [t["batch"] for t in a["timings"]] == [8, 1]
    result = private_credits(a, spec=a["pin"], requests=BytesIO(raw), targets=BytesIO(keys))
    assert len(result["items"]) == 9
    if name == "babilong":
        assert all(row["credit"] == 1 for row in result["items"])
        assert all(item["tokens"] == 2 and item["eos"] for item in a["predictions"])
        assert a["timings"][0]["scheduled_slots"] == 24


def test_no_unpinned_or_offloaded_model():
    kw, _, _ = invocation("babilong")
    for patch in (
        {"snapshot": dict(SNAPSHOT, revision="c" * 40)},
        {"fixture": False},
        {"encoder": replace(kw["encoder"], tokenizer_sha256="6" * 64)},
    ):
        with pytest.raises(ValueError):
            predict_reference(ToyReference(), **dict(kw, **patch))
    invalid = {"post": deepcopy(SNAPSHOT)}
    with pytest.raises(ValueError):
        reference_pin(invalid, "post")
    invalid["post"]["model"] = "Qwen/Qwen3.5-35B-A3B"
    with pytest.raises(ValueError):
        reference_pin(dict(invalid, base=SNAPSHOT), "post")

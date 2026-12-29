import hashlib
from io import BytesIO
import json

import pytest
import torch

import model
from evaluation import benchmark as b


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True).encode()


def fixture(suite="hellaswag", mode="choice", *, count=2):
    rows = []
    for i in range(count):
        r = dict(id=str(i), suite=suite, prompt="query", answer="A", references=["hidden"])
        if mode == "choice":
            r["choices"] = [" A", " B"]
        rows.append(r)
    payload = b"".join(encode(r) + b"\n" for r in rows)
    revision = dict(repo="https://example.org/fixture", revision="c" * 40)
    pin = dict(
        id=suite,
        mode=mode,
        normalization="sum",
        split="synthetic",
        dataset=revision,
        scorer=dict(revision, entrypoint="fixture.score"),
        limit=1 if mode == "choice" else 5,
        count=count,
        template_sha256=sha(b"fixture"),
        scorer_sha256=sha(b"scorer"),
        export_sha256=sha(payload),
    )
    return pin, payload


def tokenizer_bytes():
    tokenizers = pytest.importorskip("tokenizers")
    vocab = {f"v{i}": i for i in range(4, 96)}
    vocab.update(dict(query=0, A=1, B=2, unk=3))
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="unk"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    return tok.to_str().encode()


def invoke(monkeypatch, pin, payload):
    raw = encode(dict(suites=[pin]))
    tokenizer = tokenizer_bytes()
    monkeypatch.setattr(b, "TOKENIZER", sha(tokenizer))
    torch.manual_seed(33)
    m = model.LaLaLanD(model.tiny(True)).eval()
    return b.predict_export(
        m,
        registry=raw,
        registry_sha256=sha(raw),
        suite=pin["id"],
        export_sha256=pin["export_sha256"],
        template=b"fixture",
        stream=BytesIO(payload),
        tokenizer=tokenizer,
        identity=dict(track="base", checkpoint="a" * 64),
        batch=8,
        eos=95,
    )


def receipt(report):
    return dict(
        prediction_sha256=b.digest(report),
        export_sha256=report["pin"]["export_sha256"],
        scorer_sha256=report["pin"]["scorer_sha256"],
        revision=report["pin"]["scorer"]["revision"],
        items=[dict(id="0", credit=1.0), dict(id="1", credit=0.0)],
        official=dict(score=0.5),
    )


def ingest(report, result):
    raw = encode(result)
    return b.import_scores(report, raw, receipt_sha256=sha(raw))


def test_authenticate_before_exposure_and_strip_answers(monkeypatch):
    pin, payload = fixture("mmlu_pro")
    with pytest.raises(ValueError):
        next(b.requests(BytesIO(payload + b" "), pin))
    requests = list(b.requests(BytesIO(payload), pin))
    assert set(vars(requests[0])) == {"key", "prompt", "choices"}
    first = invoke(monkeypatch, pin, payload)
    other = payload.replace(b'"answer": "A"', b'"answer": "B"')
    assert sha(other) != sha(payload)
    second = invoke(monkeypatch, dict(pin, export_sha256=sha(other)), other)
    assert first["predictions"] == second["predictions"]
    scores = ingest(first, receipt(first))
    assert scores["official"] == {"score": 0.5} and scores["mean_credit"] == 0.5
    assert scores["observed_batch_sizes"] == [2] and scores["gpu_seconds_per_full_credit"] is None
    with pytest.raises(ValueError):
        ingest(second, receipt(first))
    with pytest.raises(ValueError):
        ingest(first, dict(receipt(first), items=[]))


def test_pins_variants_duplicates_and_split_confusion():
    pin, payload = fixture("ruler", "generate")

    def resolve(spec):
        raw = encode(dict(suites=[spec]))
        return b.export_pin(raw, sha(raw), "ruler", sha(payload))

    assert (
        resolve(dict(pin, exports=[dict(length=4096), dict(export_sha256="f" * 64, length=8192)]))[
            "length"
        ]
        == 4096
    )
    for bad in (
        dict(count=None),
        dict(exports=[{}, {}]),
        dict(scorer_sha256=None),
        dict(limit=None),
        dict(dataset=dict(pin["dataset"], revision="main")),
        dict(mode="isolated_code"),
    ):
        with pytest.raises(ValueError):
            resolve({**pin, **bad})
    raw = encode(dict(suites=[dict(pin, id="math_500")]))
    with pytest.raises(ValueError):
        b.export_pin(raw, sha(raw), "math_500", sha(payload))
    duplicate = payload.splitlines(keepends=True)[0] * 2
    with pytest.raises(ValueError):
        list(b.requests(BytesIO(duplicate), dict(pin, export_sha256=sha(duplicate))))
    with pytest.raises(ValueError):
        b._track(dict(track="post", checkpoint="f" * 64))


def test_isolated_code_uses_only_external_receipt(monkeypatch):
    pin, payload = fixture("humaneval_plus", "isolated_code")
    report = invoke(monkeypatch, dict(pin, runner_sha256="b" * 64), payload)
    result = receipt(report)
    runner = dict(
        image_sha256="b" * 64, network=False, read_only=True, non_root=True, isolated=True
    )
    assert ingest(report, dict(result, runner=runner))["count"] == 2
    for field, value in (
        ("image_sha256", "a" * 64),
        ("network", True),
        ("read_only", False),
        ("isolated", False),
    ):
        with pytest.raises(ValueError):
            ingest(report, dict(result, runner={**runner, field: value}))


def test_choice_boundaries_and_generation_limit(monkeypatch):
    pin, payload = fixture("ceval")
    bad = payload.replace(b'" A"', b'"A"')
    with pytest.raises(ValueError, match="boundary"):
        invoke(monkeypatch, dict(pin, export_sha256=sha(bad)), bad)
    pin, payload = fixture("gsm8k", "generate")
    result = invoke(monkeypatch, pin, payload)
    assert all(p["tokens"] <= 5 for p in result["predictions"])
    with pytest.raises(ValueError):
        invoke(monkeypatch, dict(pin, limit=16384), payload)


def test_metadata_registry_refuses_inference_and_allows_choice_limit_zero():
    pin, payload = fixture("ceval")
    pin.update(limit=0, expected_rows=2)
    raw = encode(dict(state="metadata-only", suites=[pin]))
    with pytest.raises(ValueError, match="not locked"):
        b.export_pin(raw, sha(raw), "ceval", sha(payload))
    raw = encode(dict(state="locked", suites=[pin]))
    assert b.export_pin(raw, sha(raw), "ceval", sha(payload))["limit"] == 0
    pin.update(expected_rows=3)
    raw = encode(dict(state="locked", suites=[pin]))
    with pytest.raises(ValueError):
        b.export_pin(raw, sha(raw), "ceval", sha(payload))

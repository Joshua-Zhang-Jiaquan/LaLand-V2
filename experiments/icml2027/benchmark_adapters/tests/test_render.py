"""Every displayed string is fabricated. No dataset, task template or scorer is loaded."""

from dataclasses import replace
from io import BytesIO
import json
from types import SimpleNamespace

import pytest

from benchmarks.verify import EXPECTED, REGISTRY
from benchmark_adapters.export import Encoder, prepare
from benchmark_adapters.protocol import (
    ARCHIVE_DIGESTS,
    ENCODER_FIELDS,
    private_credits,
    verify_release,
)
from benchmark_adapters.render import (
    CHOICE,
    CODE,
    LONG,
    MATH,
    SOURCE_SHA256,
    VERBATIM,
    Variant,
    canonical,
    digest,
    render,
    source,
)


class SyntheticTokens:
    def encode(self, value, *, add_special_tokens):
        assert add_special_tokens is False
        if value[-2:] in (" A", " B", " C", " D") and value.endswith(("A", "B", "C", "D")):
            tokens = [ord(x) for x in value[:-2]] + [200000 + ord(value[-1])]
        else:
            tokens = [ord(x) for x in value]
        return SimpleNamespace(ids=tokens)


ENCODER = Encoder("1" * 64, SyntheticTokens(), 250000, 0, 4096)


def variant(name):
    lang = "zh" if name in ("cmath", "ceval", "cmmlu") else "code" if name == CODE else "en"
    return Variant(name, "fabricated", lang, "2" * 64, 2048 if name in LONG else None)


def fields(name):
    if name in VERBATIM:
        return {"prompt": "  fabricated Ω body.\n  "}
    if name in MATH:
        return {"problem": "fabricated operand"}
    if name in LONG:
        f = {"context": "fabricated long content", "question": "fabricated question"}
        if name == "longbench_v2":
            f["options"] = ["one", "two", "three", "four"]
        return f
    if name == "boolq":
        return {"passage": "fabricated boolean text", "question": "fabricated boolean"}
    key = {"hellaswag": "context", "piqa": "goal", "winogrande": "sentence"}.get(name, "question")
    q = "fabricated _ sentence" if name == "winogrande" else "fabricated 例"
    return {key: q, "options": [f"cand-{i}" for i in range(min(4, CHOICE[name][1]))]}


def example(name, index=0):
    answer = (
        0
        if name in CHOICE
        else None if name == CODE else ["A"] if name == "longbench_v2" else ["hidden"]
    )
    return f"source-only-{index}", "private-cluster", fields(name), answer


def bundle(v, rows, encoder=ENCODER):
    prompts, keys = BytesIO(), BytesIO()
    rec = prepare(v, rows, encoder, requests=prompts, targets=keys)
    return rec, prompts.getvalue(), keys.getvalue()


def fixture_registry(v, rec):
    """Syntactic fixture, never a signed release. Use only with fabricated rows."""
    meta = source(v.suite)
    n = meta.get("expected_rows", rec["count"])
    spec = {k: x for k, x in meta.items() if k != "expected_rows"}
    spec.update({k: rec[k] for k in ("count", "template_sha256", "export_sha256")})
    if v.suite == CODE:
        spec["runner_sha256"] = "7" * 64
    spec["protocol"] = {
        "name": "internal-zero-shot-v1",
        "ledger": SOURCE_SHA256,
        "track": "base",
        "targets_sha256": rec["targets_sha256"],
        "clusters": rec["clusters"],
        "source_rows": n,
        "excluded_rows": n - rec["count"],
        "encoders": {rec["tokenizer_sha256"]: {k: rec[k] for k in ENCODER_FIELDS}},
        **{k: "3" * 64 for k in ARCHIVE_DIGESTS},
    }
    return {"version": 1, "state": "locked", "suites": [spec]}


def check_lock(v, rec, fixture):
    raw = canonical(fixture)
    return verify_release(v, rec, registry=raw, trusted_sha256=digest(raw))


@pytest.mark.parametrize("name", EXPECTED)
def test_every_suite_is_blind_and_compatible_with_frozen_evaluator(name):
    from evaluation.benchmark import requests, _encode

    v = variant(name)
    count = 500 if name == "math_500" else 2
    rec, raw, keys = bundle(v, (example(name, i) for i in range(count)))
    assert rec["state"] == "prepared" and rec["count"] == count
    assert rec["max_total"] > rec["max_prompt"] and rec["clusters"] == 1
    assert b"source-only" not in raw and b"private-cluster" not in raw and b"hidden" not in raw
    assert b"prompt" not in keys
    spec = check_lock(v, rec, fixture_registry(v, rec))
    assert spec["id"] == name
    predictions = []
    for case in requests(BytesIO(raw), spec):
        r = _encode(case, ENCODER.tokenizer, spec)
        if name in CHOICE:
            assert case.choices[:2] == (" A", " B")
            assert spec["normalization"] == "sum"
            result = dict(choice=0, nll=[0.5 + i for i in range(len(case.choices))], text=" A")
        else:
            assert not case.choices
            result = dict(text="A" if name == "longbench_v2" else " hidden\n", tokens=4, eos=True)
        predictions.append(dict(id=case.key, request=r["request"], **result))
    prediction = {"pin": spec, "track": "base", "predictions": predictions[::-1]}
    kwargs = dict(spec=spec, requests=BytesIO(raw), targets=BytesIO(keys))
    if name == CODE:
        with pytest.raises(ValueError, match="isolated"):
            private_credits(prediction, **kwargs)
        assert b"references" not in keys
    else:
        result = private_credits(prediction, **kwargs)
        assert result["kind"] == "internal"
        assert [x["credit"] for x in result["items"]] == [1] * count
    if name in VERBATIM:
        assert json.loads(raw.splitlines()[0])["prompt"] == fields(name)["prompt"]
    if name == "ceval":
        assert spec["split"] == "val"
    if name == "boolq":
        assert "A. no\nB. yes" in json.loads(raw.splitlines()[0])["prompt"]


def test_true_long_input_and_both_caps_are_preserved_without_truncation():
    v = replace(variant("ruler"), native_prompt_cap=524288 - 128)
    body = "x" * (524288 - 128)
    row = ("fixture", "cluster", {"prompt": body}, ["secret"])
    big = replace(ENCODER, context=524288)
    rec, raw, _ = bundle(v, [row], big)
    assert rec["max_total"] == big.context
    assert json.loads(raw)["prompt"] == body
    with pytest.raises(ValueError, match="native prompt"):
        bundle(replace(v, native_prompt_cap=v.native_prompt_cap - 1), [row], big)
    with pytest.raises(ValueError, match="insufficient model"):
        bundle(v, [row], replace(big, context=big.context - 1))


def test_answers_and_source_metadata_do_not_change_requests():
    v = variant("arc_easy")
    a = example(v.suite)
    b = ("changed", "another cluster", a[2], 1)
    rec, x, k = bundle(v, [a])
    other, y, l = bundle(v, [b])
    assert x == y and k != l and rec["targets_sha256"] != other["targets_sha256"]
    for field in ("answer", "key", "rationale", "document_id", "reference", "solution"):
        with pytest.raises(ValueError, match="unapproved"):
            render(v, 0, {field: "secret", **a[2]})
    with pytest.raises(ValueError, match="duplicate"):
        bundle(v, [a, a])
    with pytest.raises(ValueError, match="zero-based"):
        bundle(v, [(*a[:3], True)])


def test_failure_modes_for_labels():
    class BadTokens:
        def __init__(self, failure):
            self.failure = failure

        def encode(self, value, *, add_special_tokens):
            tokens = [ord(x) for x in value]
            if value[-2:] in (" A", " B", " C", " D"):
                if self.failure == "boundary":
                    tokens[0] += 1
                elif self.failure == "merged":
                    tokens[-1] = 65
            return SimpleNamespace(ids=tokens)

    for name in ("mmlu_pro", "ceval"):
        for failure in ("boundary", "merged", "single-token"):
            enc = replace(ENCODER, tokenizer=BadTokens(failure))
            with pytest.raises(ValueError, match=failure):
                bundle(variant(name), [example(name)], enc)


def test_reject_unpinned_and_wrong_grading_environment():
    v = variant("nolima")
    rec, raw, keys = bundle(v, [example(v.suite)])
    with pytest.raises(ValueError, match="independent lock"):
        verify_release(v, rec, registry=REGISTRY.read_bytes(), trusted_sha256=SOURCE_SHA256)
    fixture = fixture_registry(v, rec)
    with pytest.raises(ValueError, match="untrusted"):
        verify_release(v, rec, registry=canonical(fixture), trusted_sha256="0" * 64)
    for patch in (
        {"split": "dev"},
        {"mode": "choice", "normalization": "sum"},
        {"limit": 5},
        {"template_sha256": "e" * 64},
    ):
        fixture = fixture_registry(v, rec)
        fixture["suites"][0].update(patch)
        with pytest.raises(ValueError):
            check_lock(v, rec, fixture)
    for key, value in (
        ("encoders", {}),
        ("source_rows", 6),
        ("track", "joint"),
        ("targets_sha256", "a" * 64),
        ("contamination_sha256", "pending"),
    ):
        fixture = fixture_registry(v, rec)
        fixture["suites"][0]["protocol"][key] = value
        with pytest.raises(ValueError):
            check_lock(v, rec, fixture)
    v = variant("math_500")
    rec, _, _ = bundle(v, [example(v.suite)])
    with pytest.raises(ValueError, match="500-case"):
        check_lock(v, rec, fixture_registry(v, rec))


def test_private_scoring_rejects_decision_and_reference_changes():
    from evaluation.benchmark import requests, _encode

    v = variant("mmlu")
    rec, raw, keys = bundle(v, [example(v.suite)])
    spec = check_lock(v, rec, fixture_registry(v, rec))
    case = next(requests(BytesIO(raw), spec))
    r = _encode(case, ENCODER.tokenizer, spec)
    item = dict(id=case.key, request=r["request"], choice=0, nll=[0, 0, 2, 1], text=" A")

    def score(patch, targets=keys):
        report = dict(pin=spec, track="base", predictions=[dict(item, **patch)])
        return private_credits(report, spec=spec, requests=BytesIO(raw), targets=BytesIO(targets))

    assert score({})["items"][0]["credit"] == 1
    for patch in (
        dict(request="0" * 64),
        dict(text=" B"),
        dict(choice=1),
        dict(nll=[1, 0, 1, 2]),
        dict(nll=[1, float("nan"), 2, 3]),
    ):
        with pytest.raises(ValueError):
            score(patch)
    with pytest.raises(ValueError, match="changed prompt or target"):
        score({}, keys.replace(b'"answer_index":0', b'"answer_index":1'))


def test_sink_must_be_new_and_separate():
    v = variant("boolq")
    stream = BytesIO()
    with pytest.raises(ValueError, match="separate"):
        prepare(v, [example(v.suite)], ENCODER, requests=stream, targets=stream)
    with pytest.raises(ValueError, match="fresh"):
        prepare(v, [example(v.suite)], ENCODER, requests=BytesIO(b"old"), targets=stream)

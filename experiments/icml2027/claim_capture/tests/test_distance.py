"""Private-memory adapter tests on invented development rows, no corpus or checkpoint."""

from copy import deepcopy
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import model
from claim_audit import distance as audit
from claim_capture import distance as d
from evaluation import long_context as mem


def _spec(source):
    key = [mem.VERSION, "development", "english", 16384, source, "binding"]
    return dict(
        domain="english",
        span=16384,
        depth=6,
        source=source,
        families=mem.digest([mem.digest(["synthetic", source])]),
        seed=int(mem.digest(key)[:8], 16),
        kind="constructed",
        split="development",
    )


def _forbidden(*args, **kwargs):
    raise AssertionError("unexpected access")


@torch.inference_mode()
def test_tiny_parity_and_isolation(monkeypatch):
    # Only this test substitutes the 96 assigned IDs of the real miniature pilot.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(25)
        m = model.LaLaLanD(model.tiny(True)).eval()
    monkeypatch.setattr(d, "TEXT_VOCAB", m.cfg.text_vocab)
    doc = np.random.default_rng(13).integers(96, size=16384, dtype="<u4")
    spec = _spec(mem._digest(doc))
    expected = mem.evaluate_trial(m, doc, spec)
    prompts, answers, *_ = mem.construct(doc, spec)
    prompts.flags.writeable = False
    prompt = mem._digest(prompts)
    monkeypatch.setattr(mem, "construct", _forbidden)
    monkeypatch.setattr(mem, "_bindings", _forbidden)
    monkeypatch.setattr(mem, "evaluate_trial", _forbidden)
    routing, output, vector = d.capture(m, prompts, spec=spec, prompt_sha256=prompt)
    assert d.validate_blind(routing, output, vector, spec=spec) is None
    assert mem._digest(prompts) == prompt
    assert routing == {k: v for k, v in expected.items() if k not in (*audit.FIELDS, "first_nll")}
    assert vector.shape == (96,) and vector.dtype == torch.float32 and vector.is_contiguous()
    assert vector.device.type == "cpu" and not vector.requires_grad
    # The reviewer sees a frozen witness and the intervention targets, never a new forward.
    monkeypatch.setattr(mem, "read", _forbidden)
    target = dict(
        prompt=prompt,
        answer=answers[0].tolist(),
        alternate=answers[2].tolist(),
        fixed=answers[3].tolist(),
    )
    frozen = deepcopy((routing, output, target, spec))
    saved = vector.clone()
    actual = d.grade(routing, output, vector, target, spec=spec)
    assert actual["first_nll"] == pytest.approx(expected["first_nll"], abs=d.NLL_ATOL, rel=0)
    assert {**actual, "first_nll": expected["first_nll"]} == expected
    assert (routing, output, target, spec) == frozen and torch.equal(vector, saved)
    source = spec["source"]
    replay = audit.grade({"cp": {source: actual}}, {"cp": {source: output}}, {source: target})
    assert replay["cp"][source] == {key: expected[key] for key in audit.FIELDS}


def test_full_vocabulary_and_unavailable_routes(monkeypatch):
    cfg = SimpleNamespace(max_seq=16384, text_vocab=d.TEXT_VOCAB, family="window")
    m = SimpleNamespace(training=False, cfg=cfg)
    spec = _spec("a" * 64)
    x = np.full((5, 16384 - 32), d.TEXT_VOCAB - 1, dtype="<u4")
    prompt = mem._digest(x)
    contexts = [SimpleNamespace(index=i, length=x.shape[1]) for i in range(5)]

    def read(_, ctx, *, generate):
        assert generate
        logits = torch.zeros(1, d.TEXT_VOCAB)
        logits[0, -1 - ctx.index] = math.log(2)
        output = torch.full((1, 32), ctx.index)
        return logits, output, torch.full((1, 2), -1), {}, None

    monkeypatch.setattr(mem, "_branches", lambda *args: iter(contexts))
    monkeypatch.setattr(mem, "read", read)
    r, y, z = d.capture(m, x, spec=spec, prompt_sha256=prompt)
    assert r["region_metric"] == "unavailable" and all(r[k] is None for k in mem.ROUTING)
    assert y == dict(prompt=prompt, first=d.TEXT_VOCAB - 1, generated=[[i] * 4 for i in range(5)])
    assert z.shape == (d.TEXT_VOCAB,) and int(z.argmax()) == y["first"]


def _fake():
    spec = _spec("a" * 64)
    p, later = mem._placement(spec["span"], spec["depth"], np.random.default_rng(spec["seed"]))
    r = dict(
        **spec,
        **dict.fromkeys(mem.ROUTING, 1),
        gap=spec["span"] - 52 - p,
        latest_gap=spec["span"] - 52 - later,
        region_metric="shortlist_induced_top4",
        prompt="b" * 64,
    )
    a, b, c = [list(range(i, i + 4)) for i in (1, 5, 9)]
    t = dict(prompt=r["prompt"], answer=a, alternate=b, fixed=c)
    y = dict(prompt=r["prompt"], first=5, generated=deepcopy([a, b, b, c, a]))
    z = torch.full((d.TEXT_VOCAB,), math.log(0.5 / (d.TEXT_VOCAB - 1)), dtype=torch.float32)
    z[y["first"]] = math.log(0.5)
    return spec, r, y, z, t


def test_separate_initial_prediction_and_updated_answer():
    spec, r, y, z, t = _fake()
    for routed in (True, False):
        if not routed:
            r = {**r, **dict.fromkeys(mem.ROUTING), "region_metric": "unavailable"}
        actual = d.grade(r, y, z, t, spec=spec)
        assert [actual[k] for k in audit.FIELDS] == [0, 1, 0, 1, 0, 1, 0]
        assert actual["first_nll"] == -float(z[1])
        stale = deepcopy(y)
        stale["generated"][2] = t["answer"]
        actual = d.grade(r, stale, z, t, spec=spec)
        assert actual["latest"] == 0 and actual["stale"] == 1
        assert {k: actual[k] for k in r} == r


def test_reject_unpaired_or_misrouted_witness():
    spec, r, y, z, t = _fake()
    for changes in (
        {"first_nll": 1.0},
        {"stale": 0},
        {"prompt": "c" * 64},
        {"gap": r["gap"] - 1},
        {"latest_gap": r["latest_gap"] + 1},
        {"families": "d" * 64},
        {"depth": 6.0},
        {"hit": True},
        {"region_hit": 2},
        {"shortlist_hit": 0},
        {"retained": 0},
        {"region_metric": "unavailable"},
        {"region_metric": "guess"},
    ):
        with pytest.raises(ValueError):
            d.validate_blind({**r, **changes}, y, z, spec=spec)
    for changes in (
        {"first": False},
        {"first": 1},
        {"first": d.TEXT_VOCAB},
        {"generated": y["generated"][:-1]},
        {"generated": [[0, 0, 0, -1]] * 5},
        {"generated": [[0, 0, 0, True]] * 5},
        {"prompt": "0" * 64},
        {"exact": 0},
    ):
        with pytest.raises(ValueError):
            d.validate_blind(r, {**y, **changes}, z, spec=spec)
    for changes in (
        {"answer": t["alternate"]},
        {"fixed": [0, 13, 14, d.TEXT_VOCAB]},
        {"alternate": [1]},
        {"prompt": "c" * 64},
        {"stale": 0},
    ):
        with pytest.raises(ValueError):
            d.grade(r, y, z, {**t, **changes}, spec=spec)


def test_reject_incomplete_or_inconsistent_distribution():
    spec, r, y, z, _ = _fake()
    for bad in (
        None,
        z.double(),
        z[None],
        z[:-1].log_softmax(0),
        z.clone().requires_grad_(),
        torch.stack((z, z), 1)[:, 0],
        z.roll(1),
        z - 0.001,
        z.clone().index_fill_(0, torch.tensor([0]), float("nan")),
        z.clone().index_fill_(0, torch.tensor([0]), -float("inf")),
    ):
        with pytest.raises(ValueError):
            d.validate_blind(r, y, bad, spec=spec)


def test_bad_prompts_and_spec_fail_before_inference(monkeypatch):
    monkeypatch.setattr(mem, "_branches", _forbidden)
    m = SimpleNamespace(training=False, cfg=SimpleNamespace(max_seq=16384, text_vocab=d.TEXT_VOCAB))
    x = np.zeros((5, 16384 - 32), dtype="<u4")
    spec = _spec("a" * 64)
    prompt = mem._digest(x)
    for bad in (x[:4], x[:, :-1], x.astype(">u4"), x.astype("<i4"), x.astype("<f4")):
        with pytest.raises(ValueError):
            d.capture(m, bad, spec=spec, prompt_sha256=prompt)
    for changes in ({"seed": 42}, {"answer": []}, {"depth": True}, {"domain": "qa"}):
        with pytest.raises(ValueError):
            d.capture(m, x, spec={**spec, **changes}, prompt_sha256=prompt)
    with pytest.raises(ValueError):
        d.capture(m, x, spec=spec, prompt_sha256="b" * 64)
    for value in (d.TEXT_VOCAB, 1):  # unassigned ID, then disagreement in a reused prefix
        x[1, 0] = value
        with pytest.raises(ValueError):
            d.capture(m, x, spec=spec, prompt_sha256=mem._digest(x))

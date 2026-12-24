from collections import Counter
from copy import deepcopy

import numpy as np
import pytest
import torch

from laland import hl_evaluate
from laland.hl_checkpoint import publish
from laland.hl_config import recipe
from laland.hl_context import coverage
from laland.hl_data import Corpus, fixture, pack
from laland.hl_evaluate import dev, finite, incremental, promotion
from laland.hl_model import Pair
from laland.hl_reference import snapshot_digest, verify_snapshot
from laland.hl_report import cost, paired
from laland.packing import next_task


@torch.no_grad()
def test_real_evaluation_path_without_updates(tmp_path):
    raw = fixture(tmp_path / "input")
    pack(raw, tmp_path / "tiny", 32)
    data = Corpus(tmp_path / "tiny")
    p = Pair(recipe("tiny"), "iterative").eval()
    info = dev(p, data, "dev", 16, 1, ("no_history", "shuffle", "zero_gate"))
    assert set(info["domains"]) == {"english", "chinese", "math", "qa"}
    x = [2, 3, 4, 5, 7, 1, 2, 5, 8]
    result, _, s = incremental(p, x, "test", limit=4, chunk=3)
    assert finite(s) and result == p.generate([x], 4)[0]


def test_promotion_is_recomputed():
    rows = [
        dict(
            lang=s,
            trial=i,
            depth=i % 10,
            hit=i < 14,
            hit4=i < 14,
            hit8=None,
            ranked=[int((i % 10 + 0.5) / 10 * 1022)] if i < 14 else [],
            target=[1] * 4,
            prediction=[1 if i < 2 else 2] * 4,
            removed_prediction=[2] * 4,
            latest=True,
            unrelated=True,
            exact=i < 2,
            removed=False,
            stride=8,
            query_end=131072 - 8,
            read_anchor=131072 - 8,
        )
        for s in ("en_cc", "zh_cc")
        for i in range(20)
    ]
    nll = dict(english=1.0, chinese=2.0)
    assert promotion(rows, nll, nll, 131072, False)
    assert not promotion(rows, nll, nll, 524288, False)
    assert not promotion(rows, dict(nll, chinese=2.1), nll, 131072, False)
    for flag in ("false", 1, None):
        with pytest.raises(ValueError, match="boolean capacity"):
            promotion(rows, nll, nll, 524288, flag)
    for key, bad in (
        ("hit", 2),
        ("exact", 1),
        ("removed", "false"),
        ("ranked", []),
        ("prediction", [2] * 4),
        ("removed_prediction", [1] * 4),
        ("target", [-1] * 4),
    ):
        with pytest.raises(ValueError):
            promotion([dict(rows[0], **{key: bad}), *rows[1:]], nll, nll, 131072, True)
    rows[0].update(hit=False, hit4=False, ranked=[])
    assert not promotion(rows, nll, nll, 131072, True)
    rows[0]["read_anchor"] -= 8
    with pytest.raises(ValueError, match="complete query"):
        promotion(rows, nll, nll, 131072, True)


@torch.inference_mode()
def test_invalid_eligible_logits_and_padded_rows():
    p = Pair(dict(recipe("tiny"), text_vocab=95), "iterative").eval()
    assert incremental(p, [1, 3, 5], "finite", 4)[0]
    p.low.final.weight[0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite eligible"):
        incremental(p, [1, 3, 5], "invalid", 4)


@pytest.mark.parametrize("stride", [4, 8, 16])
@torch.inference_mode()
def test_retrieval_reads_after_complete_query(monkeypatch, stride):
    torch.manual_seed(12)
    pair = Pair(recipe("tiny", stride=stride), "slow", history=True).eval()
    raw = np.random.default_rng(41).integers(0, 101, 2048).tolist()
    monkeypatch.setattr(hl_evaluate, "heldout", lambda *args: raw)
    prompts = []
    reads = []

    def capture(model, prompt, *args):
        prompts.append(prompt.copy())
        return incremental(model, prompt, *args)

    monkeypatch.setattr(hl_evaluate, "incremental", capture)
    hook = pair.high.archive.q.register_forward_hook(lambda _, x, y: reads.append(y[0, -1].clone()))
    rows = hl_evaluate.retrieval(pair, None, "dev", 1024, 1)
    for row in rows:
        hl_evaluate.check_trial(row, 1024, stride, 4, 101)
    assert len(prompts) == 12 and len(rows) == 2
    assert all(r["read_anchor"] == r["query_end"] == 1024 - stride for r in rows)
    assert all(len(p) == 1024 - stride + 1 for p in prompts)
    assert all(p[-8:] == raw[1024:1032] for p in prompts[:3])
    assert prompts[3][-8:] == raw[1044:1052]
    prompt = prompts[0]
    # Last (fourth) prefill block. No other anchor is reached while decoding.
    query = reads[3]
    prompt[-1] = (prompt[-1] + 1) % 101
    incremental(pair, prompt, ("en_cc", 0), 4)
    assert not torch.equal(reads[-1], query)
    hook.remove()


def test_reject_undercovered_extension():
    demand = Counter()
    rows = []
    for _ in range(160):
        task = next_task(demand, 65536)
        demand[task] += 65536
        rows.append((65536, task))
    assert not coverage(rows, 65536, len(rows) * 65536)["shortfalls"]
    with pytest.raises(ValueError, match="90%"):
        coverage([(n, "span" if t == "math" else t) for n, t in rows], 65536, len(rows) * 65536)


def test_degraded_panel_is_never_promoted():
    ref = dict(
        suite="panel",
        panel="pinned",
        track="base",
        batch=8,
        items=[
            dict(domain=d, id=str(i), correct=True, seconds=1.0, gpu_seconds=0.125)
            for i, d in enumerate(("chinese", "english", "code", "math"))
        ],
    )
    candidate = deepcopy(ref)
    for row in candidate["items"]:
        row["correct"] = False
    out = paired(candidate, ref)
    assert not out["quality"] and out["ci95"] == [-100.0, -100.0] and cost(candidate) is None
    with pytest.raises(ValueError):
        paired(candidate, dict(ref, batch=1))


def test_reference_snapshot_must_match_track_and_revision(tmp_path):
    for file in ("weights.safetensors", "config.json", "tokenizer.json", "generation_config.json"):
        (tmp_path / file).write_bytes(b"fixture")
    lock = tmp_path / "panel.json"
    pin = dict(
        model="Qwen/Qwen3.5-35B-A3B-Base", revision="a" * 40, checkpoint=snapshot_digest(tmp_path)
    )
    publish(lock, dict(references={"base": pin}))
    assert verify_snapshot(tmp_path, lock, "base", pin["revision"]) == pin
    with pytest.raises(ValueError, match="revision"):
        verify_snapshot(tmp_path, lock, "base", "b" * 40)
    with pytest.raises(ValueError, match="track"):
        verify_snapshot(tmp_path, lock, "post", pin["revision"])
    publish(lock, dict(references={"base": pin, "post": dict(pin, model="Qwen/Qwen3.5-35B-A3B")}))
    with pytest.raises(ValueError, match="reused"):
        verify_snapshot(tmp_path, lock, "base", pin["revision"])
    publish(lock, dict(references={"base": pin}))
    (tmp_path / "weights.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="local files"):
        verify_snapshot(tmp_path, lock, "base", pin["revision"])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@torch.inference_mode()
def test_nonfinite_decisions(tmp_path, monkeypatch, bad):
    import json
    from types import SimpleNamespace

    from laland.data import checksum
    from laland.hl_panel import TASKS, panel
    from laland.hl_reference import Reference

    pair = Pair(dict(recipe("tiny"), text_vocab=97)).eval()
    logits = pair.low.logits

    def corrupt(hidden):
        scores = logits(hidden)
        scores[..., 83] = bad  # even a non-choice text score invalidates the inference
        return scores

    monkeypatch.setattr(pair.low, "logits", corrupt)
    with pytest.raises(ValueError, match="Nonfinite"):
        pair.generate([[2, 3]], 1)
    with pytest.raises(ValueError, match="Nonfinite"):
        incremental(pair, [2, 3], "bad")
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        "".join(
            json.dumps(dict(id=i, suite=task, prompt="p", labels=["A", "B"], answer="A")) + "\n"
            for i, task in enumerate(TASKS)
        )
    )
    spec = tmp_path / "panel.json"
    publish(
        spec,
        dict(
            items=cases.name,
            sha256=checksum(cases),
            revisions=dict.fromkeys(TASKS, "r"),
            limits=dict.fromkeys(TASKS, 1),
            references=dict(
                base=dict(model="Qwen/Qwen3.5-35B-A3B-Base", revision="a" * 40, checkpoint="b" * 64)
            ),
        ),
    )
    tok = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=[ord(text) % 97]))
    with pytest.raises(ValueError, match="Nonfinite"):
        panel(pair, tok, spec, "base", 1)
    ref = Reference.__new__(Reference)
    ref.text_vocab = 97
    scores = torch.zeros(1, 101)
    scores[:, 97:] = bad
    assert ref.checked_scores(None, scores)[:, 97:].isneginf().all()
    scores[:, 0] = bad
    with pytest.raises(ValueError, match="Nonfinite"):
        ref.checked_scores(None, scores)


@pytest.mark.parametrize("decode", [False, True])
@torch.inference_mode()
def test_timing_validates_every_decision(decode):
    from types import SimpleNamespace

    from laland.hl_panel import performance

    scores = torch.zeros(1, 101)
    scores[:, 97:] = -torch.inf
    invalid = scores.clone()
    invalid[:, 42] = float("nan")
    state = SimpleNamespace(slot=0)
    pair = SimpleNamespace(
        low=SimpleNamespace(
            embed=SimpleNamespace(weight=scores),
            text_vocab=97,
            logits=lambda h: scores if decode else invalid,
        ),
        initial=lambda *a, **kw: state,
        generate=lambda *a, **kw: None,
        hidden=lambda *a: (scores[:, None], state, None, None),
        step=lambda *a: (invalid[:, None], state),
    )
    store = SimpleNamespace(
        windows=lambda _: 1, window=lambda *_: [dict(ids=np.zeros(4096, dtype=int))]
    )
    with pytest.raises(ValueError, match="Nonfinite"):
        performance(pair, store, 1, 1, 1)

from collections import Counter
from copy import deepcopy

import numpy as np
import pytest
import torch

from laland import hl_evaluate
from laland.hl_config import recipe
from laland.hl_context import coverage
from laland.hl_data import Corpus, fixture, pack
from laland.hl_evaluate import dev, finite, incremental, promotion
from laland.hl_model import Pair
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
            depth=i % 10,
            hit=i < 14,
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
    rows[0]["hit"] = False
    assert not promotion(rows, nll, nll, 131072, True)
    rows[0]["read_anchor"] -= 8
    with pytest.raises(ValueError, match="complete query"):
        promotion(rows, nll, nll, 131072, True)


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

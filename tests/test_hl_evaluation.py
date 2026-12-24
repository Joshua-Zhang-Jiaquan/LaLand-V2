from collections import Counter
from copy import deepcopy

import pytest
import torch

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
        dict(lang=s, depth=i % 10, hit=i < 14, exact=i < 2, removed=False)
        for s in ("en_cc", "zh_cc")
        for i in range(20)
    ]
    nll = dict(english=1.0, chinese=2.0)
    assert promotion(rows, nll, nll, 131072, False)
    assert not promotion(rows, nll, nll, 524288, False)
    assert not promotion(rows, dict(nll, chinese=2.1), nll, 131072, False)
    rows[0]["hit"] = False
    assert not promotion(rows, nll, nll, 131072, True)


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

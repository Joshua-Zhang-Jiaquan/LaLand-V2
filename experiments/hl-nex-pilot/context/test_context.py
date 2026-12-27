"""Check alignment, stream forking, matched labels and schedule constraints on CPU."""

import torch
from torch.nn import functional as F
from laland.hl_config import recipe
from laland.hl_model import Pair
from laland.hl_evaluate import incremental
from probe import score
from recall import PAGES, examples, query
from round import plan


def test_suffix():
    torch.manual_seed(42)
    pair = Pair(recipe("tiny"), "iterative").eval()
    ids = torch.randint(0, 101, (1, 1024))
    with torch.inference_mode():
        for width in (512, 1024):
            logits = pair(ids[:, -width:])
            reference = F.cross_entropy(logits[0, -257:-1], ids[0, -256:])
            assert abs(reference.item() - score(pair, ids, width)) < 1e-5


def test_forked_retrieval():
    torch.manual_seed(42)
    pair = Pair(recipe("tiny"), "iterative").eval()
    doc = torch.randint(0, 101, (1, 17000))
    (base, inserts), keys, answers = examples(doc)
    assert torch.equal(base, doc[0, :16384])
    with torch.inference_mode():
        _, state, _, _ = pair.hidden(inserts[None, :4081], pair.initial(1))
        original = state.fork()
        measures = query(pair, state, keys, answers, 4096)
        assert state.position == 4081
        for a, b in zip(state.tensors(), original.tensors(), strict=True):
            assert torch.equal(a, b)
        expected = dict(hits=0, first=0, exact=0)
        for j, page in enumerate(PAGES):
            assert torch.equal(inserts[page * 128 : page * 128 + 8], keys[j])
            seq = inserts[:4081].tolist() + keys[j].tolist()
            pred, ranked, _ = incremental(pair, seq, j, limit=4, chunk=512)
            expected["hits"] += int(page in ranked[0, -1].tolist())
            expected["first"] += int(pred[0] == answers[j, 0].item())
            expected["exact"] += int(pred == answers[j].tolist())
        assert expected == measures


def test_schedule():
    out = plan()
    assert out["total_new_positions"] == 889192448
    assert sum(out["linked_window_demand"].values()) == 1024
    for arm in out["arms"]:
        assert arm["extension"]["accumulation"] == 4
        assert arm["warm"]["accumulation"] == 2

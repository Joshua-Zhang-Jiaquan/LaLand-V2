import numpy as np
import pytest
from collections import Counter
from curriculum import assign, link, masks, N, COUNT


class Text:
    class Tokens:
        def __init__(self, x):
            self.ids = x

    def encode(self, text, add_special_tokens=False):
        return self.Tokens(list(text.encode()))

    def decode(self, ids):
        return bytes(ids).decode(errors="replace")


@pytest.mark.parametrize("task", ["span", "related", "update", "math"])
def test_training_links(task):
    original = np.random.default_rng(98).integers(0, 255, N, dtype=np.uint32)
    meta = {"source": "zh_cc", "doc": "fake"}
    ids, mask, links = link(original, task, meta, Text())
    active = np.ones(len(ids), dtype=bool)
    for l, r in mask:
        active[l:r] = False
    assert len(links) == COUNT
    for tag in links:
        a, b = tag["answer"]
        assert active[a:b].all() and not active[tag["query_start"] : a].any()
        assert (a - 1) % 8 == 0 and tag["query_start"] - max(tag["evidence"]) > 4096
        if task == "math":
            assert ids[a:b].max() <= 57 and ids[a:b].min() >= 48
        else:
            p = tag["evidence"][-1] + 8
            assert np.array_equal(ids[a:b], ids[p : p + 4])
        active[a:b] = False
    assert not active.any()


def test_schedule():
    rows = [
        dict(split="train", doc=str(i), source="qa_llama_nemotron_text" if i < 400 else "en_cc")
        for i in range(4096)
    ]
    rows.append(dict(split="dev", doc="reserved", source="en_cc"))
    plan = assign(rows)
    assert plan == assign(list(reversed(rows)))
    assert "reserved" not in plan and all(str(j) in plan for j in range(400))
    assert Counter(plan.values()) == dict(span=410, related=256, math=205, update=153)


def test_reject_bad_anchors():
    with pytest.raises(ValueError):
        masks([(1024, 1028)])

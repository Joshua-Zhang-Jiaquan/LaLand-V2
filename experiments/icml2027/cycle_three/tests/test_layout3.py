"""Synthetic development panels and eight-rank CPU evaluation, with no live data."""

from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from confirmation_training.binding import bind
from cycle_three import layout
from cycle_two import layout as previous
from evaluation import development as dev
from evaluation import linked
from training import train


class Model(torch.nn.Module):
    cfg = SimpleNamespace(decoder="ar", text_vocab=128, retrieval="lexical")
    bos = torch.zeros(1)

    def __init__(self):
        super().__init__()
        self.seeds = []

    def commit(self, tokens):
        assert not self.training and tokens.shape == (1, 16352)

    def predict(self, state, seed, diagnostics):
        self.seeds.append(seed)
        page = torch.tensor([[0, 1]])
        diagnostics.update(regions=page[:, None], candidates=page[:, None], shortlist=page[:, None])
        return torch.zeros(1, 128), torch.zeros(1, 32, dtype=torch.long), page, self.bos


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    docs = np.random.default_rng(73).integers(128, size=(4, 64, 16896), dtype="<u4")
    # Exercise an original duplicate, a crossed boundary and a cycle-two duplicate.
    for j, start in enumerate((16128, 16209, 16384)):
        docs[3, j, -256:] = docs[0, j, start : start + 256]
    docs[3, 3:5, -1] = 128
    docs.flags.writeable = False
    lengths = np.arange(1, 129, dtype="int32")

    def scores(model, seq, *, head_off):
        assert not model.training and not head_off
        assert seq.size(0) in (1, 2) and seq.size(1) in (4096, 16384)
        return [
            dict(
                nll=float(seq.size(1) == 4096) + 1,
                first=3.0,
                accuracy=0.1,
                first_accuracy=0.2,
                background=0.4,
            )
            for _ in seq
        ]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dev, "panel", lambda _: docs)
        mp.setattr(dev, "byte_lengths", lambda _: lengths)
        mp.setattr(dev, "score_suffix", scores)
        model = Model().eval()
        parts = [layout.evaluate(model, root, rank, 8, 16384) for rank in range(8)]
        yield root, docs, parts, model.seeds


def test_final_suffixes_and_coverage(panel):
    root, docs, parts, _ = panel
    counts = layout.exclusions(root)
    assert counts["qa"] == dict(special=2, duplicate=3, balance=0, scored=59)
    for domain in dev.DOMAINS[:3]:
        assert counts[domain] == dict(special=0, duplicate=0, balance=5, scored=59)
    assert sorted(len(p["rows"]) for p in parts) == [24, 24, 28, 32, 32, 32, 32, 32]
    result = layout.aggregate(parts[::-1])
    assert layout.cases(result) == layout.commitment(root)
    assert len(result["rows"]) == 236 and len(result["trials"]) == 40
    assert layout.summary(result)["documents"] == 236
    shared = {
        dev._digest(x[i : i + 256]) for group in docs for x in group for i in range(16128, 16385)
    }
    for row in result["rows"]:
        d = dev.DOMAINS.index(row["domain"])
        record = docs[d, row["id"] + (5 if d == 3 else 0)]
        assert row["source"] == dev._digest(record[512:16896])
        assert row["suffix"] == dev._digest(record[16640:16896])
        assert row["suffix"] not in shared
        assert row["bytes"] == int((record[-256:] + 1).sum())
    assert result["causal"] == 1
    layout.paired(result, deepcopy(result))
    assert not layout.gate(result, result)
    with pytest.raises(ValueError):
        previous.aggregate(parts)
    with pytest.raises(ValueError):
        dev.aggregate(parts)


def test_fresh_retrieval_both_languages(panel):
    _, docs, parts, seeds = panel
    result = layout.aggregate(parts)
    assert len(seeds) == 160 and len(set(seeds)) == 40 and min(seeds) > 29040
    archive, current, old_pos = set(), set(), set()
    for d, domain in enumerate(dev.DOMAINS[:2]):
        positions = set()
        trials = [r for r in result["trials"] if r["domain"] == domain]
        for j, row in enumerate(trials):
            for doc, ordinal in (
                (docs[d, j, :16384], j),
                (docs[d, j + 40, 256:16640], previous._ordinal(d, j)),
            ):
                x, _, pos = dev.probe(doc, 16384, ordinal, 4200 + d * 100 + ordinal)
                old_pos.add(pos)
                archive.add(dev._digest(x))
            doc = docs[d, j + 20, 512:]
            index = layout._ordinal(d, j)
            args = (doc, 16384, index, 4200 + d * 100 + index)
            x, y, pos = layout.probe(*args)
            original, targets, old = dev.probe(*args)
            assert dev._digest(x) == row["source"]
            assert row["gap"] == 16384 - 52 - pos
            assert pos % 128 == 0 and pos != old
            assert np.array_equal(y, targets)
            assert np.array_equal(original[1], x[1])
            assert np.array_equal(x[[0, 2, 3], pos : pos + 12], original[[0, 2, 3], old : old + 12])
            assert np.array_equal(x[:, old : old + 12], np.tile(doc[old : old + 12], (4, 1)))
            positions.add(pos)
            current.add(row["source"])
        assert len(positions) == 20 and positions.isdisjoint(old_pos)
        bins = [10 * p // 16384 for p in positions]
        assert [bins.count(k) for k in range(10)] == [2] * 10
    assert len(current) == 40 and len(archive) == 80 and current.isdisjoint(archive)


@pytest.mark.parametrize("retrieve", [True, False])
def test_train_evaluate_dev_with_odd_last_batch(panel, monkeypatch, retrieve):
    root, _, full, _ = panel
    parts = (
        full
        if retrieve
        else [layout.evaluate(Model().eval(), root, rank, 8, 16384, False) for rank in range(8)]
    )
    monkeypatch.setattr(linked, "linked_evaluate", lambda m, p, r, w: {"linked_rank": r})
    monkeypatch.setattr(linked, "linked_aggregate", lambda rows: dict(count=len(rows)))

    def gather(row):
        if "linked_rank" in row:
            assert retrieve and row["linked_rank"] == rank
            return [dict(linked_rank=r) for r in range(8)]
        assert row == parts[rank]
        return parts

    hook = bind(
        train.evaluate_dev,
        development_api=layout.development_api,
        gather=gather,
        dist=SimpleNamespace(get_rank=lambda: rank, get_world_size=lambda: 8),
        torch=SimpleNamespace(
            bfloat16=torch.bfloat16,
            inference_mode=torch.inference_mode,
            autocast=lambda *a, **kw: nullcontext(),
        ),
    )
    model = Model()
    recipe = SimpleNamespace(model="research")
    pin = layout.commitment(root, retrieve)
    for rank in range(8):  # Rank five holds the singleton batch in each domain.
        result = hook(model, root, recipe, 16384, retrieve)
        assert model.training and train.development_api(recipe) == (dev, linked)
        assert layout.cases(result) == pin
        assert len(result["trials"]) == (40 if retrieve else 0)
        assert result.get("linked") == (dict(count=8) if retrieve else None)
        assert layout.summary(result)["probes"] == (40 if retrieve else 0)


@pytest.mark.parametrize(
    "fault", ["domain", "missing", "gap", "duplicate", "suffix", "rank", "panel"]
)
def test_refuse_mixed_or_changed_cases(panel, fault):
    _, _, parts, _ = panel
    changed = deepcopy(parts)
    if fault == "domain":
        changed[0]["rows"][0]["domain"] = "qa"
    elif fault == "missing":
        changed[1]["rows"].pop()
    elif fault == "gap":
        changed[0]["trials"][0]["gap"] += 128
    elif fault == "duplicate":
        changed[0]["trials"][0]["source"] = changed[1]["trials"][0]["source"]
    elif fault == "suffix":
        changed[0]["rows"][0]["suffix"] = "f" * 64
    elif fault == "rank":
        changed[1]["rank"], changed[0]["rank"] = 0, 1
    elif fault == "panel":
        changed[0]["panel"] = previous.PANEL
    with pytest.raises(ValueError):
        layout.paired(layout.aggregate(parts), layout.aggregate(changed))


def test_refuse_exhausted_targets(panel):
    _, docs, _, _ = panel
    bad = docs.copy()
    bad[3, 5, -1] = 128
    with pytest.raises(ValueError, match="insufficient"):
        layout._select(bad[:, :, 512:], np.ones(128))

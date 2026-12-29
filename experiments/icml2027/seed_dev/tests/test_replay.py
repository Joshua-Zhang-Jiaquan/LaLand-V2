"""Exact tiny-model checks against the registered, unmodified scoring path."""

import numpy as np
import pytest
import torch

import architecture
from evaluation import development as dev, linked
from seed_dev import protocol as p, replay as r


def tiny():
    torch.manual_seed(145)
    cfg = p.spec()["config"]["architecture"]
    return architecture.build_model(architecture.preset(**dict(cfg, size="tiny"))).eval()


@pytest.mark.parametrize("task", linked.TASKS)
@torch.inference_mode()
def test_query_rebuild_matches_original_readout_and_rng(task, monkeypatch):
    model = tiny()
    tokens = np.random.default_rng(25).integers(0, 96, 512, dtype=np.uint32)
    ends = [288, 352, 480]
    annotations = [
        dict(answer=(a, a + 3 + (i % 2)), evidence=[0] if task == "span" else [0, 128])
        for i, a in enumerate(ends)
    ]
    base = 222100
    registered = linked.score_document(model, tokens, annotations, task, base)
    history, masks = [], []
    raw, score_slots = model.commit, model.score_slots

    def commit(piece, state=None, seeds=None, **kwargs):
        offset = state.keys.size(1) * 16 if state is not None else 0
        history.append((offset, piece.size(1), seeds))
        return raw(piece, state, seeds=seeds, **kwargs)

    def slots(h, bank, key, **kwargs):
        if isinstance(key, torch.Tensor) and key.dtype == torch.bool:
            masks.append(key.clone())
        return score_slots(h, bank, key, **kwargs)

    monkeypatch.setattr(model, "commit", commit)
    monkeypatch.setattr(model, "score_slots", slots)
    legacy, aligned, work = r.document(model, tokens, annotations, task, base)
    assert legacy == registered
    assert work["legacy_positions"] == ends[-1] and work["aligned_positions"] == sum(ends)
    assert work["latent_changed"] == len(ends) and work["latent_max_abs"] > 0
    expected = []
    for q, a in enumerate(ends):
        previous = ends[q - 1] if q else 0
        expected.append((previous, a - previous, None))
        cuts = [0, *ends[: q + 1]]
        expected.extend((lo, hi - lo, base + q) for lo, hi in zip(cuts[:-1], cuts[1:], strict=True))
    assert history == expected
    assert len(masks) == 8 * len(ends)
    for q in range(len(ends)):
        assert all(torch.equal(masks[q * 8 + k], masks[q * 8 + 4 + k]) for k in range(4))
        # Independent implementation of a fresh query prefix with original boundaries.
        state = None
        cursor = 0
        for end in ends[: q + 1]:
            state = raw(dev._tensor(model, tokens[None, cursor:end]), state, seeds=base + q)
            cursor = end
        prepared, _ = linked._read(model, state, base + q, "learned")
        a, b = annotations[q]["answer"]
        stale = dev._tensor(model, tokens[8:12]) if task == "update" else None
        assert aligned[q]["learned"] == linked._score(
            model, prepared, base + q, dev._tensor(model, tokens[a:b]), stale
        )
        assert {**legacy[q], "learned": aligned[q]["learned"]} == aligned[q]


@torch.inference_mode()
def test_unchanged_single_key_labels_and_all_four_seeds(monkeypatch):
    m = tiny()
    x = np.random.default_rng(51).integers(0, 96, 512, dtype=np.uint32)
    original = dev.retrieval_row(m, x, 512, 1, 7)
    commits, signals = [], []
    commit, predict = m.commit, m.predict

    def spy_commit(ids, **kwargs):
        commits.append((ids.clone(), kwargs.get("seeds")))
        return commit(ids, **kwargs)

    def spy_predict(*args, **kwargs):
        signals.append(kwargs["seed"])
        return predict(*args, **kwargs)

    monkeypatch.setattr(m, "commit", spy_commit)
    monkeypatch.setattr(m, "predict", spy_predict)
    old, new = r.single_key(m, x, 1, 7, n=512)
    assert old == original
    assert signals == [9027] * 8
    assert [seed for _, seed in commits] == [None] * 4 + [9027] * 4
    assert all(torch.equal(commits[j][0], commits[j + 4][0]) for j in range(4))
    assert old["source"] == new["source"]
    with pytest.raises(ValueError, match="bounds"):
        r.single_key(m, x, 1, 7, n=32768)


def test_route_drift_blocks_both_target_scores(monkeypatch):
    m = tiny()
    x = np.random.default_rng(87).integers(0, 96, 512, dtype=np.uint32)
    read = linked._read
    seen = []

    def bad(*a, **k):
        result, route = read(*a, **k)
        seen.append(route)
        if len(seen) == 2:
            route["pages"].reverse()
        return result, route

    monkeypatch.setattr(linked, "_read", bad)
    monkeypatch.setattr(linked, "_score", lambda *a, **k: pytest.fail("target access"))
    with pytest.raises(ValueError, match="routing"):
        r.document(m, x, [dict(answer=(320, 324), evidence=[0])], "span", 210000)
    assert len(seen) == 2
    m.train()
    with pytest.raises(ValueError, match="persistent"):
        r.document(m, x, [], "span", 210000)

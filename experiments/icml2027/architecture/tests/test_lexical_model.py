"""Independent scalar oracle, causality, checkpointing and memory accounting."""

from collections import defaultdict
from dataclasses import asdict
from unittest.mock import patch

import pytest
import torch

import architecture as a
from architecture import archive, lexical
from architecture.tests.test_model import assert_dense_gradients


def scalar(page_rows):
    """Pure Python event update and literal exact-overlap score at each boundary."""
    postings = defaultdict(list)

    def features(page):
        raw = {x: 16 + i for i, x in enumerate(page)}
        raw.update({(x, y): 2 * (17 + i) for i, (x, y) in enumerate(zip(page, page[1:]))})
        return raw

    def bucket(key):
        if type(key) is int:
            return key
        return 262144 + ((1000003 * key[0] ^ 104729 * key[1]) % 262144)

    outputs = []
    for p, page in enumerate(page_rows):
        if p % 2 == 0:
            visible = features(page_rows[p - 1]) if p else {}
            found = {j for key in visible for j in postings[bucket(key)][1:]}

            def score(j):
                source = features(page_rows[j])
                return sum(w for key, w in visible.items() if key in source), j

            ranking = sorted((j for j in found if score(j)[0]), key=score, reverse=True)
            for j in (p - 2, p - 3):
                if len(ranking) < 2 and j >= 0 and j not in ranking:
                    ranking.append(j)
            assert len(ranking) <= 62
            outputs.append(ranking + [-1] * (62 - len(ranking)))
        for code in set(map(bucket, features(page))):
            postings[code] = [p] + postings[code][:2]
    return outputs, postings


def route(pages, segment):
    ids = index = None
    results = []
    pos = 0
    for piece in pages.split(segment, 1):
        ids = archive.Pages.append(ids, piece)
        positions = pos + torch.arange(0, piece.size(1), 2)
        output, index = lexical.lookup(piece, positions, pos, index, ids, len(piece))
        pos += piece.size(1)
        results.append(output)
    return torch.cat(results, 1), index, ids


def test_matches_independent_oracle_including_collisions_and_repeat_runs():
    rng = torch.Generator().manual_seed(219)
    x = torch.randint(0, 1 << 18, (2, 78, 16), generator=rng, dtype=torch.int32)
    x[0] %= 19
    x[0, 12:42] = 0
    x[0, 57:65] = x[0, 3].clone()
    x[1, 0] = 0
    x[1, 5] = torch.tensor([104729, 213571] * 8)  # pair hash collision with (0,0)
    x[1, 25] = 262143
    x[1, 45:55] = x[1, 25].clone()
    expected = [scalar(row.tolist()) for row in x]
    full, index, ids = route(x, 78)
    assert lexical._buckets(x)[1, 5, 16] == lexical._buckets(x)[1, 0, 16]
    assert (full[1, 3, :2] == torch.tensor([4, 3])).all()  # collision alone earns no credit
    assert full.tolist() == [record[0] for record in expected]
    for b, (_, entries) in enumerate(expected):
        assert int((index[b] >= 0).sum()) == sum(map(len, entries.values()))
        for key, history in entries.items():
            assert index[b, key].tolist() == (history + [-1] * 3)[:3]
    assert (full < 2 * torch.arange(39)[None, :, None] - 1).logical_or(full < 0).all()
    for cut in (2, 6, 8, 32, 64):
        other, state, _ = route(x, cut)
        assert torch.equal(other, full) and torch.equal(state, index)
    prior = index.clone()
    probe, unchanged = lexical.lookup(None, torch.tensor([78]), 78, index, ids, 2)
    assert torch.equal(unchanged, prior) and unchanged is index
    assert probe[:, 0].tolist() == [scalar(row.tolist() + [[88] * 16])[0][-1] for row in x]


def test_index_bounds_alignment_and_capability():
    for options in (
        dict(supervision="gain"),
        dict(supervision="evidence"),
        dict(archive="host"),
        dict(correction="evicted"),
        dict(max_seq=524320),
        dict(text_vocab=262145, mask_id=262145, vocab_size=262146),
    ):
        with pytest.raises(ValueError):
            a.preset("tiny", **{"retrieval": "lexical", "supervision": "none", **options})
    x = torch.full((1, 2, 16), 262143, dtype=torch.int32)
    ids = archive.Pages((x,))
    pos = torch.tensor([0])
    for bad in (torch.tensor([1]), torch.tensor([2]), torch.tensor([0.0])):
        with pytest.raises(ValueError):
            lexical.lookup(x, bad, 0, None, ids, 1)
    for bad in (x + 1, -x):
        with pytest.raises(ValueError):
            lexical.lookup(bad, pos, 0, None, archive.Pages((bad,)), 1)
    with pytest.raises(ValueError):
        lexical.lookup(None, pos + 32768, 32768, None, None, 1)
    with pytest.raises(ValueError):
        lexical.lookup(None, pos + 2, 2, None, ids, 1)
    with pytest.raises(ValueError):
        lexical.lookup(x, pos, 0, None, ids, 1, text_vocab=96)
    with pytest.raises(ValueError):
        lexical.lookup(x, pos, 0, None, archive.Pages((x.long(),)), 1)
    # Simulate the last legal block with high vocabulary IDs and a replicated
    # prior prefix. This exercises the upper 15-bit page and 18-bit token bounds.
    prior = torch.full((1, *lexical.INDEX_SHAPE), -1, dtype=torch.int32)
    codes = lexical._buckets(x[:, 0]).unique()
    prior[0, codes] = torch.tensor([32765, 32764, 32763], dtype=torch.int32)
    ids = archive.Pages((x[:, :1].expand(-1, 32768, -1),))
    output, after = lexical.lookup(x, pos + 32766, 32766, prior, ids, 1)
    assert output[0, 0, :2].tolist() == [32764, 32763]
    assert after[0, codes].tolist() == [[32767, 32766, 32765]] * len(codes)
    assert prior[0, codes].tolist() == [[32765, 32764, 32763]] * len(codes)


@pytest.mark.parametrize("decoder,copy_dim", [("ar", 0), ("diffusion", 64)])
def test_frozen_router_packed_streamed_backward_and_no_training_label_dependency(decoder, copy_dim):
    torch.manual_seed(12)
    c = a.preset(
        "tiny",
        retrieval="lexical",
        supervision="none",
        memory="gated",
        refinement="deterministic",
        location="persistent",
        rounds=2,
        decoder=decoder,
        hierarchy=decoder == "diffusion",
        copy_dim=copy_dim,
    )
    m = a.build_model(asdict(c))
    ids = torch.randint(0, c.text_vocab, (2, 224))
    active = torch.zeros_like(ids, dtype=torch.bool)
    active[1, -4:] = True
    labels = torch.randint(0, 13, (2, 7, 2))
    rows = (ids, *a.corruption(ids, active, 18, decoder=c.decoder))
    assert not any(p.requires_grad for p in m.router.parameters())
    reference = None
    for options in (dict(policy=(1, 32, 0)), dict(segment=64, group=2, evidence=labels)):
        m.zero_grad(set_to_none=True)
        with (
            patch.object(m.router.k, "forward", side_effect=AssertionError("learned router")),
            patch.object(m.router.q, "forward", side_effect=AssertionError("learned router")),
        ):
            result = m(*rows, **options)
            assert result[1].eq(0).all()
            (result[0].mean() / 224).backward()
        assert_dense_gradients(m)
        current = [r.detach() for r in result] + [p.grad for p in m.parameters() if p.requires_grad]
        if reference is None:
            reference = current
        else:
            for actual, expected in zip(current, reference, strict=True):
                torch.testing.assert_close(actual, expected, atol=3e-6, rtol=5e-4)


@pytest.mark.parametrize("decoder,copy_dim", [("ar", 64), ("diffusion", 0)])
@torch.no_grad()
def test_inference_only_prefix_partial_block_no_future_and_single_write(decoder, copy_dim):
    torch.manual_seed(205)
    cfg = a.preset(
        "tiny",
        retrieval="lexical",
        supervision="none",
        decoder=decoder,
        memory="gated",
        copy_dim=copy_dim,
        refinement="deterministic",
        rounds=2,
        location="persistent",
    )
    m = a.build_model(cfg).eval()
    x = torch.randint(96, (2, 10, 32))
    blocks = 6
    k = 21 if decoder == "ar" else 5

    def score(y):
        rot = m.rotation(y)
        diag = {}
        plan, bank, chosen, _, _ = m.prepare(y, rot, False, False, diagnostics=diag)
        noisy = y.clone()
        if decoder == "diffusion":
            noisy[:, :, k:] = cfg.mask_id
        step = 1 if decoder == "ar" else (32 - k + 7) // 8
        h = m.denoise(noisy, y.new_full(y.shape[:2], step), rot, plan, bank)[0]
        return (
            m.score_slots(h, bank, (slice(None), blocks, k)),
            diag["candidates"][:, : blocks + 1],
            chosen[:, : blocks + 1],
        )

    expected = score(x)
    altered = x.clone()
    altered[:, blocks, k:] = (x[:, blocks, k:] + 1) % 96
    altered[:, blocks + 1 :] = x[:, :3].flip(1)
    torch.testing.assert_close(expected, score(altered), atol=0, rtol=0)
    diag = {}
    first = m.predict(None, generate=False, diagnostics=diag)
    assert first[2].eq(-1).all()
    assert diag["candidates"].shape == (1, 1, 62) and diag["candidates"].eq(-1).all()
    prefix = x[:, :blocks].flatten(1)
    state = m.commit(prefix)
    start = x[:, blocks, :k]
    with (
        patch.object(lexical, "_append", wraps=lexical._append) as writes,
        patch.object(lexical, "_rerank", wraps=lexical._rerank) as queries,
    ):
        first, y, chosen, _, new = m.predict(
            state, prefix=start, return_state=True, diagnostics=diag
        )
        assert writes.call_count == queries.call_count == 1
    torch.testing.assert_close(first, expected[0], atol=2e-6, rtol=1e-4)
    assert torch.equal(chosen, expected[2][:, -1])
    assert torch.equal(diag["candidates"][:, 0], expected[1][:, -1])
    assert torch.equal(diag["shortlist"], diag["candidates"][..., :16])
    assert torch.equal(diag["regions"], archive.regions(diag["shortlist"]))
    assert torch.equal(start, y[:, :k])
    full = m.commit(torch.cat((prefix, y), 1))
    assert torch.equal(new.index, full.index)
    assert torch.equal(new.copy_ids.dense(), full.copy_ids.dense())
    assert torch.equal(state.copy_ids.dense().flatten(1), prefix)
    assert state.route.size(2) == 0
    assert (
        m.predict(state, prefix=start, diagnostics={"no_sparse": True}, generate=False)[2]
        .eq(-1)
        .all()
    )
    other = a.load_without_copy(cfg, m.state_dict())
    rescore = other.predict(state, prefix=start, generate=False)[0]
    head_off = m.predict(state, prefix=start, generate=False, diagnostics={"no_copy": True})[0]
    torch.testing.assert_close(rescore, head_off)


@torch.no_grad()
def test_profile_counts_one_shared_id_archive_and_no_repeated_read():
    from controls.meter import instrument

    c = a.preset("tiny", retrieval="lexical", supervision="none", copy_dim=64)
    model = instrument(a.build_model(c).eval())
    x = torch.randint(96, (2, 128))
    d = {}
    state = model.commit(x, diagnostics=d)
    assert d["lexical"]["posting_probes"] == 0
    assert d["lexical"]["sorted_events"] == 2 * 8 * 31
    model.predict(state, diagnostics=d, return_state=True)
    assert d["lexical"] == lexical.work(2, 8, 0, 1, 1)
    assert model.meter["index_host_bytes"] == 2 * 6 * 2**20
    assert model.meter["copy_id_host_bytes"] == 2 * 160 * 4
    assert model.meter["inserted_pages"] == 2 * 10 and model.meter["index_queries"] == 2
    assert model.meter["index_candidates"] <= 124
    assert model.meter["h2d_bytes"] == model.meter["d2h_bytes"] == 0


@torch.no_grad()
def test_bf16_actual_path_equals_externally_ranked_pages_on_synthetic_bindings():
    from dataclasses import replace
    from architecture.tests.distinct_probe import streams

    torch.manual_seed(8)
    cfg = a.preset("tiny", retrieval="lexical", supervision="none", copy_dim=64, memory="gated")
    actual = a.build_model(cfg).eval()
    external = a.build_model(replace(cfg, retrieval="exhaustive")).eval()
    external.load_state_dict(actual.state_dict(), strict=True)
    x = streams(718, 2)[0].view(2, -1, 32)
    forced = torch.tensor([scalar(row.reshape(-1, 16).tolist())[0] for row in x])[..., :2]
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        rot = actual.rotation(x)
        result = actual.prepare(x, rot, False, False)
        reference = external.prepare(x, rot, False, False, diagnostics={"force": forced})
        torch.testing.assert_close(result[:3], reference[:3], atol=0, rtol=0)

"""Tiny CPU regressions for streamed checkpoint state and SDPA scratch storage."""

import gc
from unittest.mock import patch

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

import controls
from controls import attention


def fixture(family, n, rows=1, layers=1):
    torch.manual_seed(193)
    cfg = controls.preset("tiny", family=family, layers=layers)
    model = controls.build_model(cfg)
    ids = torch.randint(cfg.text_vocab, (rows, n))
    answers = torch.zeros_like(ids, dtype=torch.bool)
    if rows > 1:
        answers[1, -3:] = True
    return model, (ids, *controls.corruption(ids, answers, 88))


def concatenated(q, k, v, past, cfg):
    """Original dense training path. Keep this independent of the new cache."""
    assert cfg.family == "dense"
    if past is not None:
        k = torch.cat((past.keys, k), 2)
        v = torch.cat((past.values, v), 2)
    return attention.sdpa(q, k, v), attention.LayerCache(k, v)


@pytest.mark.parametrize("bf16", (False, True))
@pytest.mark.parametrize("family", controls.FAMILIES)
def test_grouped_replay_matches_uncheckpointed_reference(family, bf16):
    # Multiple replay boundaries, a short last segment and an uneven answer row.
    model, inputs = fixture(family, 416, rows=2, layers=2)

    def run(ck):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cpu", torch.bfloat16, enabled=bf16, cache_enabled=False):
            result = model(*inputs, segment=64, group=2, ck=ck)
        loss = result[0][0] / 416 + result[0][1] / 3
        loss.backward()
        return [x.detach() for x in result] + [p.grad.clone() for p in model.parameters()]

    baseline = concatenated if family == "dense" else attention.exact
    with patch.object(attention, "exact", baseline):
        expected = run(False)
    actual = run(True)
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, reference, rtol=0, atol=0)


def test_dense_training_shares_chunks_and_preserves_inference_state():
    model, (ids, *_) = fixture("dense", 224)
    first = model.commit(ids[:, :32])
    _, second = model.hidden_causal(ids[:, 32:96], first, ck=True)
    _, third = model.hidden_causal(ids[:, 96:160], second, ck=True)
    for name in ("keys", "values"):
        prefix = getattr(first.layers[0], name)
        previous = getattr(second.layers[0], name).chunks
        current = getattr(third.layers[0], name).chunks
        assert isinstance(prefix, torch.Tensor) and prefix is previous[0]
        assert len(current) == 3 and len(previous) == 2
        assert all(a is b for a, b in zip(previous, current[:2], strict=True))
        assert all(t.untyped_storage().nbytes() == t.numel() * t.element_size() for t in current)
    final = model.commit(ids[:, 160:], third)
    full = model.commit(ids)
    assert isinstance(final.layers[0].keys, torch.Tensor)
    assert isinstance(final.layers[0].values, torch.Tensor)
    torch.testing.assert_close(final.last, full.last, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("segments,group", [(4, 1), (8, 2), (16, 4), (16, 16), (32, 4)])
def test_dense_tensor_storage_is_linear_and_concatenations_expire(segments, group):
    """Count actual unique backing storage including views before backward."""
    model, inputs = fixture("dense", 64 * segments)
    segment, sdpa = model._segment, attention.sdpa
    persistent = {}
    temporary = []
    peak_payload = 0

    def capture(*args):
        cost, state = segment(*args)
        for item in (state.layers[0].keys, state.layers[0].values):
            for tensor in item.chunks:
                storage = tensor.untyped_storage()
                persistent[StorageWeakRef(storage)] = storage.nbytes()
        return cost, state

    def temporary_prefix(q, k, v):
        nonlocal peak_payload
        if k.size(2) > 64:
            for t in (k, v):
                storage = t.untyped_storage()
                temporary.append((StorageWeakRef(storage), storage.nbytes()))
            # Include recomputations during the backward pass.
            live_bytes = sum(size for ref, size in temporary if not ref.expired())
            peak_payload = max(peak_payload, live_bytes)
        return sdpa(q, k, v)

    with (
        patch.object(model, "_segment", capture),
        patch.object(attention, "sdpa", temporary_prefix),
    ):
        with torch.autocast("cpu", torch.bfloat16, cache_enabled=False):
            cost = model(*inputs, segment=64, group=group)[0]
        gc.collect()
        assert len(temporary) == 2 * (segments - 1)
        assert all(ref.expired() for ref, _ in temporary)
        live = sum(size for ref, size in persistent.items() if not ref.expired())
        piece_pair = 2 * 64 * model.cfg.kv_heads * model.cfg.dh * 2
        retained = segments - group if group < segments else segments - 1
        assert 0 < live <= retained * piece_pair
        cost.sum().backward()
        assert peak_payload == segments * piece_pair
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


@pytest.mark.parametrize("family", ("window", "sparse", "hybrid"))
def test_nested_cache_leaves_release_between_checkpoints(family):
    model, inputs = fixture(family, 1024)
    segment = model._segment
    observed = {}

    def capture(*args):
        cost, state = segment(*args)
        for item in (state.layers[0].keys, state.layers[0].values):
            for tensor in item.chunks if hasattr(item, "chunks") else (item,):
                storage = tensor.untyped_storage()
                observed[StorageWeakRef(storage)] = storage.nbytes()
        return cost, state

    with patch.object(model, "_segment", capture):
        with torch.autocast("cpu", torch.bfloat16, cache_enabled=False):
            cost = model(*inputs, segment=64, group=4)[0]
        gc.collect()
        live = sum(size for ref, size in observed.items() if not ref.expired())
        # Three window checkpoints or four distinct binary archive spans.
        tokens = 3 * (model.cfg.window - 1) if family == "window" else 1024
        assert 0 < live <= 2 * tokens * model.cfg.kv_heads * model.cfg.dh * 2
        cost.sum().backward()

"""Generated causal, restart and trace checks, independent of all private inputs."""

import pytest
import torch

from architecture import corruption
from remote_cues.intervention import prepare
from stream_cast.replay import exact

from stream_c4 import MODES, make, row_scope
from stream_c4.audit import compare, trace


@pytest.mark.parametrize("arm,group", [("F2", 4), ("H1", 2)])
def test_tracing_and_reuse_are_transparent(arm, group):
    start, ref = trace(arm, "native", group, audit=False)
    for mode in ("native", "both"):
        current, recorded = trace(arm, mode, group)
        assert current == start
        for (native, _), (test, count) in zip(ref, recorded, strict=True):
            assert test.keys() == native.keys()
            for name in native:
                assert not compare(native[name], test[name])["different"]
            if mode == "both":
                assert count["conversions"] == [1, 0]
                assert count["lease"]["casts"] == count["lease"]["backward"] == 1
            else:
                assert count["conversions"][0] == 4 and count["conversions"][1] >= 4
            assert count["forward"]["vocabulary_shape_mm"] >= 4


def training_prefix(net, ids, cut, group):
    net.train()
    net.zero_grad(set_to_none=True)
    answers = torch.zeros_like(ids)
    answers[:, cut - 20 : cut] = 1
    args = corruption(ids, answers, 42, decoder="ar")
    with row_scope(net):
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            ce = net(ids, *args, segment=96, group=group, seeds=[42])[0].sum()
        ce.backward()
    assert net.table.weight.grad is not None
    assert getattr(net, "_lease", None) is None
    return ce.detach(), {
        key: p.grad.clone() for key, p in net.named_parameters() if p.grad is not None
    }


@torch.no_grad()
def inference_prefix(net, row, cut):
    net.eval()
    x = row[:, -160:].view(1, 5, 32)
    _, pages, bank, h = prepare(net, row, 160)
    take = torch.arange(160, 320).view_as(x) <= cut
    n = (cut - 160) // 32 + 1
    dist = net.copy_head.combine(net.logits(h[take]), h, bank[5], take)
    return pages[:, :n], dist.float().log_softmax(-1)


@pytest.mark.parametrize(
    "arm,cut,group", [("F1", 192, 2), ("F2", 267, 4), ("H1", 267, 2), ("H2", 192, 4)]
)
def test_future_tokens_cannot_change_scores_addresses_or_ce_gradient(arm, cut, group):
    ids = torch.randint(0, 96, (1, 320), generator=torch.Generator().manual_seed(42))
    ids[:, cut - 12 : cut + 4] = ids[:, 16:32]
    changed = ids.clone()
    changed[:, cut:] = (changed[:, cut:] + 1) % 96
    for mode in MODES:
        torch.manual_seed(42)
        net = make(arm, mode, ce_chunk=13)
        original = inference_prefix(net, ids, cut)
        grad = training_prefix(net, ids, cut, group)
        if mode == "native":
            reference = original, grad
        else:
            exact(reference, (original, grad), "candidate equivalence")
        exact(original, inference_prefix(net, changed, cut), "prefix scores")
        repeat = training_prefix(net, changed, cut, group)
        # The derivatives of masked suffix elements can be signed zeros.
        assert grad[1].keys() == repeat[1].keys() and torch.equal(grad[0], repeat[0])
        for name, value in grad[1].items():
            assert torch.equal(value, repeat[1][name]), name


def test_lease_does_not_outlive_an_exception_or_allow_packed_training():
    net = make("H2", "both").train()
    ids = torch.ones(1, 64, dtype=torch.long)
    args = corruption(ids, torch.zeros_like(ids), 42, decoder="ar")
    with pytest.raises(ValueError, match="one streamed"):
        with row_scope(net):
            net(ids, *args, policy=(1, 16, 0))
    assert net._lease is None
    with pytest.raises(ValueError, match="idle training"):
        with row_scope(net), row_scope(net):
            pass
    assert net._lease is None
    with pytest.raises(ValueError, match="stress fixture"):
        make("F1", "both", ce_chunk=16)

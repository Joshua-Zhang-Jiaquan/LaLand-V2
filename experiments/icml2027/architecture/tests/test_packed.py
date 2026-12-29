"""Regression tests for the optimized packed policy."""

from unittest.mock import patch

import pytest
import torch

import architecture as a
from architecture import routing, vocabulary
import model as block


@pytest.mark.parametrize("arm", ["additive", "gated"])
@pytest.mark.parametrize("decoder", ["ar", "diffusion"])
def test_feature_reuse_and_recomputation_agree(arm, decoder):
    torch.manual_seed(951)
    c = a.preset("tiny", memory=arm, decoder=decoder)
    m = a.build_model(c)
    ids = torch.randint(c.text_vocab, (2, 384))
    mask, t, _ = a.corruption(ids, ids.eq(-1), 551, decoder=decoder)
    x = ids.reshape(2, -1, 32)
    rot = m.rotation(x)
    plan, bank, _, aux, _ = m.prepare(x, rot)
    _, anchor, _ = m.denoise(x.masked_fill(mask, c.mask_id), t, rot, plan, bank)
    assert aux.features is not None and not aux.features.requires_grad
    cached = routing.gain_labels(anchor, aux, decoder == "ar")
    expanded = routing.gain_labels(anchor, aux._replace(features=None), decoder == "ar")
    assert torch.equal(cached, expanded)
    if arm == "additive" and decoder == "diffusion":
        old = block.gain_labels(
            anchor,
            aux.old,
            aux.recent_k,
            aux.recent_v,
            aux.recent_ok,
            aux.keys.dense(),
            aux.values.dense(),
            aux.ids,
        )
        assert torch.equal(cached, old)


@pytest.mark.parametrize("limit", [0, 60])
def test_shared_bf16_table_matches_individual_casts(limit):
    torch.manual_seed(551)
    c = a.preset("tiny", memory="gated", retrieval="indexed", refinement="deterministic", rounds=2)
    m = a.build_model(c)
    ids = torch.randint(c.text_vocab, (2, 256))
    rows = ids, *a.corruption(ids, ids.eq(-1), 9)

    def run():
        m.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            out = m(*rows, policy=(1, 32, limit))
            loss = out[0].mean() / 256 + 0.05 * out[1].mean()
        loss.backward()
        return [*out, *[p.grad.detach().clone() for p in m.parameters() if p.requires_grad]]

    with patch.object(vocabulary, "view", wraps=vocabulary.view) as reads:
        cached = run()
        assert reads.call_count > 1
    with patch.object(vocabulary, "cache", return_value=None):
        direct = run()
    for got, reference in zip(cached, direct, strict=True):
        torch.testing.assert_close(got, reference, rtol=0, atol=0)


@pytest.mark.parametrize("decoder", ["ar", "diffusion"])
def test_single_stack_retention_preserves_gradients(decoder):
    torch.manual_seed(173)
    c = a.preset("tiny", hierarchy=False, decoder=decoder)
    m = a.build_model(c)
    ids = torch.randint(c.text_vocab, (1, 256))
    rows = ids, *a.corruption(ids, ids.eq(-1), 84, decoder=decoder)

    def run(keep):
        m.zero_grad(set_to_none=True)
        with patch.object(m.body[0].qkv, "forward", wraps=m.body[0].qkv.forward) as layer:
            ce, route, _, _ = m(*rows, policy=(keep, 96, 0))
            (ce + route).sum().backward()
            assert layer.call_count == (2 if keep == 0 else 1)
        return [p.grad.detach().clone() for p in m.parameters() if p.requires_grad]

    for x, y in zip(run(0), run(2), strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)

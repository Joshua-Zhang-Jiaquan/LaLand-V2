"""Exercise real packing and prediction on generated CPU tensors, without training."""

import torch
from torch.nn import functional as F

import controls
from controls import attention
from evaluation.controls import score_suffix


@torch.no_grad()
def test_production_rank_packing_with_index_sentinels(monkeypatch):
    # Exercise every actual group and the production GQA dimensions, using scalar IDs
    # in place of head vectors. No dot products or 16K square arrays are needed.
    cfg = controls.preset("200m", "window")
    b, n = 4, 16384
    ids = torch.arange(1, b * n + 1).reshape(b, 1, n, 1)
    q, k = [ids.expand(-1, h, -1, -1) for h in (cfg.n_heads, cfg.kv_heads)]
    calls = []

    def observe(query, key, value, *, attn_mask, enable_gqa):
        assert enable_gqa and query.shape == (8, 10, 128, 1)
        assert key.shape == value.shape == (8, 2, 1151, 1)
        assert torch.equal(key, -value)
        base = len(calls) * 256
        for i in range(8):
            row, local = divmod(i, 2)
            start = base + local * 128
            wanted = ids[row, 0, start : start + 128, 0]
            assert torch.equal(query[i, 0, :, 0], wanted)
            found = key[i, 0, :, 0]
            expected = torch.arange(start - 1023, start + 128)
            expected = torch.where(expected < 0, 0, expected + row * n + 1)
            assert torch.equal(found, expected)
            # Independent absolute-position oracle on both boundaries and interior rows.
            for j in (0, 1, 63, 126, 127):
                visible = (found > 0) & (found <= wanted[j]) & (wanted[j] - found < 1024)
                assert torch.equal(visible, attn_mask[i, 0, j])
        calls.append(base)
        return query

    monkeypatch.setattr(attention.F, "scaled_dot_product_attention", observe)
    out, cache = attention.exact(q, k, -k, None, cfg)
    assert len(calls) == 64 and torch.equal(out, q)
    assert torch.equal(cache.keys, k[:, :, -1023:]) and torch.equal(cache.values, -cache.keys)


@torch.no_grad()
def test_positive_path_hits_exact_28_layer_edge_and_no_further():
    # Keep depth fixed in a small model. Zero Q/K gives uniform attention.
    # A positive V channel survives every layer and residual.
    cfg = controls.preset(
        "tiny",
        "window",
        layers=28,
        window=3,
        tile=8,
        d_model=4,
        embed_width=4,
        n_heads=2,
        kv_heads=1,
        ffn=4,
    )
    model = controls.build_model(cfg).eval()
    for parameter in model.parameters():
        parameter.zero_()
    model.projection.weight.copy_(torch.eye(4))
    model.table.weight[1, 0] = 1
    model.table.weight[2, :2] = 1
    model.final.weight.fill_(1)
    for layer in model.layers:
        layer.pre.weight.fill_(1)
        layer.qkv.weight[6, 1] = cfg.window
        layer.out.weight[1, 0] = 1
    ids = torch.ones((2, 96), dtype=torch.long)
    ids[1, 7] = 2
    hidden, _ = model.hidden_causal(ids)
    changed = (hidden[0] != hidden[1]).any(-1).nonzero().flatten()
    # The changed token cannot predict itself. Last affected prediction is
    # 7 + 28 * (3 - 1) + 1, exactly the first scored suffix token.
    assert torch.equal(changed, torch.arange(8, 65))
    cache = model.commit(ids[:, :64])
    tail, _ = model.hidden_causal(ids[:, 64:], cache)
    torch.testing.assert_close(tail, hidden[:, 64:])
    assert torch.equal(tail[0, 1:], tail[1, 1:])
    assert not torch.equal(tail[0, 0], tail[1, 0])
    future = ids.clone()
    future[:, 64:] = 2
    altered, _ = model.hidden_causal(future)
    torch.testing.assert_close(altered[:, :65], hidden[:, :65], rtol=0, atol=0)
    answers = torch.zeros_like(ids, dtype=torch.bool)
    answers[:, 64:] = True
    expected = F.cross_entropy(model.logits(tail).transpose(1, 2), ids[:, 64:], reduction="none")
    costs = model(ids, *controls.corruption(ids, answers, 42), ck=False, policy=(6, 1024, 65))[0]
    torch.testing.assert_close(costs, expected.sum(-1))
    for row, labels, cost in zip(ids.split(1), answers.split(1), costs.split(1), strict=True):
        replayed = model(row, *controls.corruption(row, labels, 42), ck=False, segment=32, group=2)[
            0
        ]
        torch.testing.assert_close(replayed, cost)
    observed = score_suffix(model, ids, suffix=32)
    torch.testing.assert_close(torch.tensor([v["nll"] for v in observed]), expected.mean(-1))

"""Tiny CPU checks. No row files, tokenizer or model checkpoints are accessed."""

import pytest
import torch
import architecture
import controls
from architecture import lexical
from architecture.archive import Pages
from long_audit.shape import WIDTHS, audit

RESEARCH = {
    "lexical": dict(retrieval="lexical", supervision="none"),
    "lexical-persistent": dict(
        retrieval="lexical",
        supervision="none",
        refinement="deterministic",
        rounds=2,
        location="persistent",
    ),
    "lexical-ar": dict(retrieval="lexical", supervision="none", decoder="ar", hierarchy=False),
    "indexed-persistent-ar": dict(
        retrieval="indexed",
        supervision="evidence",
        memory="gated",
        decoder="ar",
        refinement="deterministic",
        rounds=2,
        location="persistent",
    ),
    "latent-persistent": dict(
        retrieval="exhaustive",
        supervision="evidence",
        refinement="diffusion",
        rounds=2,
        location="persistent",
        teacher_dim=16,
    ),
}
FAMILIES = tuple(RESEARCH) + controls.FAMILIES
SEED = 211


def make(family):
    torch.manual_seed(SEED)
    if family in RESEARCH:
        cfg = architecture.preset(
            "tiny", copy_dim=64, encoder_layers=1, denoiser_layers=1, **RESEARCH[family]
        )
        return architecture.build_model(cfg)
    return controls.build_model(controls.preset("tiny", family, layers=1))


def ids(n=576):
    return torch.randint(96, (1, n), generator=torch.Generator().manual_seed(31))


@pytest.mark.parametrize("family", FAMILIES)
def test_empty_cuts_group_replay_and_gradients(family):
    net = make(family)
    x = ids()
    ans = torch.zeros_like(x, dtype=torch.bool)
    ans[0, -32:-28] = True
    mask, clock, weights = architecture.corruption(x, ans, SEED, decoder=net.cfg.decoder)
    assert weights[:, :-1].eq(0).all() and weights.sum() == 4
    opts = {"seeds": [SEED]}
    if net.cfg.supervision == "evidence":
        labels = torch.full((1, 18, 2), -1, dtype=torch.long)
        labels[0, -1] = torch.tensor([0, 1])
        opts["evidence"] = labels
    if net.cfg.refinement == "diffusion":
        opts["teacher"] = torch.randn((1, 576, 16), requires_grad=True)

    def result(ck):
        net.zero_grad(set_to_none=True)
        out = net(x, mask, clock, weights, segment=32, group=16, ck=ck, **opts)
        loss = out[0].sum() / 4 + 0.05 * out[1].sum() + 0.01 * out[3].sum()
        loss.backward()
        assert torch.isfinite(loss)
        if "teacher" in opts:
            assert opts["teacher"].grad is None
        grads = {k: p.grad.clone() for k, p in net.named_parameters() if p.requires_grad}
        assert all(torch.isfinite(v).all() for v in grads.values())
        return tuple(y.detach() for y in out), grads

    torch.testing.assert_close(result(False), result(True), atol=0, rtol=0)


@pytest.mark.parametrize("family", RESEARCH)
@torch.no_grad()
def test_group_boundary_and_no_future_or_same_token(family):
    net = make(family).eval()
    x = ids().view(1, -1, 32)
    boundary, k = 16, 17
    changed = x.clone()
    changed[:, boundary, k:] = (x[:, boundary, k:] + 43) % 96
    changed[:, boundary + 1 :] = (x[:, boundary + 1 :] + 31) % 96

    def all_at_once(tokens):
        rot = net.rotation(tokens)
        plan, bank, pages, _, _ = net.prepare(tokens, rot, False, False, seeds=SEED)
        noisy = tokens.clone()
        if net.cfg.decoder == "diffusion":
            noisy[:, :, k:] = net.cfg.mask_id
        level = 1 if net.cfg.decoder == "ar" else (32 - k + 7) // 8
        h = net.denoise(noisy, tokens.new_full(tokens.shape[:2], level), rot, plan, bank)[0]
        position = (slice(None), boundary, k)
        return net.score_slots(h, bank, position), pages[:, boundary]

    expected = all_at_once(x)
    torch.testing.assert_close(expected, all_at_once(changed), rtol=0, atol=0)
    state = None
    for a, b in ((0, 1), (1, 5), (5, 13), (13, 16)):
        state = net.commit(x[:, a:b].flatten(1), state, seeds=SEED)
    assert state.keys.size(1) == 2 * boundary
    actual, _, pages, _ = net.predict(state, generate=False, prefix=x[:, boundary, :k], seed=SEED)
    torch.testing.assert_close((actual, pages), expected, rtol=2e-5, atol=3e-6)
    repeated = net.predict(state, generate=False, prefix=x[:, boundary, :k], seed=SEED)
    torch.testing.assert_close(actual, repeated[0], rtol=0, atol=0)


@pytest.mark.parametrize("family", controls.FAMILIES)
@torch.no_grad()
def test_causal_controls_cross_open_blocks(family):
    net = make(family).eval()
    x = ids()
    j = 529
    old, _ = net.hidden_causal(x)
    changed = x.clone()
    changed[:, j:] = (x[:, j:] + 39) % 96
    new, _ = net.hidden_causal(changed)
    torch.testing.assert_close(old[:, : j + 1], new[:, : j + 1], rtol=0, atol=0)
    state = None
    for start, end in ((0, 3), (3, 128), (128, 271), (271, 512), (512, j)):
        state = net.commit(x[:, start:end], state)
    assert state.length == j
    logits = net.predict(state, generate=False)[0]
    torch.testing.assert_close(logits, net.logits(old[:, j]), rtol=2e-5, atol=3e-6)


def test_lexical_last_page_address_without_long_model():
    # Zero-stride storage simulates repeated synthetic pages at the largest legal ID.
    offset = lexical.MAX_PAGES - 2
    page = torch.arange(16, dtype=torch.int32)[None, None, :]
    old = page.expand(1, offset, -1)
    appended = page.expand(1, 2, -1)
    index = torch.full((1, *lexical.INDEX_SHAPE), -1, dtype=torch.int32)
    keys = lexical._buckets(page)[0, 0]
    index[0, keys] = torch.tensor([offset - 1, offset - 2, offset - 3], dtype=torch.int32)
    pos = torch.tensor([offset])
    read, _ = lexical.lookup(None, pos, offset, index, Pages((old,)), 1)
    ids, updated = lexical.lookup(appended, pos, offset, index, Pages((old, appended)), 1)
    assert read[0, 0, :2].tolist() == [offset - 2, offset - 3]
    torch.testing.assert_close(read, ids, rtol=0, atol=0)
    assert updated[0, keys, 0].eq(32767).all() and index[0, keys, 0].eq(offset - 1).all()
    with pytest.raises(ValueError, match="capacity"):
        lexical.lookup(None, pos + 2, offset + 2, updated, Pages((old, appended)), 1)


def test_stage_sizes_and_archive_accounting():
    from data import schedule

    rows = tuple(schedule())
    assert len(rows) == 11778 and sum(n * b for _, n, b in rows) == 10**10
    assert tuple(dict.fromkeys(n for _, n, _ in rows)) == WIDTHS
    assert rows[8833:8835] == ((0, 15936, 16), (1, 65536, 16))
    assert audit(15936)["cuts"] == 4 and not audit(65536)["group_replay"]
    for width in WIDTHS:
        a = audit(width)
        if width >= 65536:
            assert a["cuts"] == width // 4096
            assert a["prefix_positions"] == width * (a["cuts"] + 1) // 2
    end = audit(524288)
    assert end["shared_kv_cache_bytes"] == 2**28
    assert end["shared_boundary_kv_bytes"] == 3 * 2**27
    assert end["sparse_control_kv_dense_zero_bytes"] == int(451.5 * 2**30)
    assert audit(524288, "1b")["sparse_control_kv_dense_zero_bytes"] == 1161 * 2**30


@pytest.mark.parametrize("family", [f for f in FAMILIES if f != "dense"])
def test_kv_backwards_traffic_across_grouped_replay(family):
    from long_audit.archive_trace import ArchiveTrace

    # Frozen long training uses segment > window. A miniature segment half
    # the tiny window would invoke the rectangular bias on its second append.
    model = (
        controls.build_model(controls.preset("tiny", "window", layers=1, window=16))
        if family == "window"
        else make(family)
    )
    x = ids(256)
    rows = (x, *architecture.corruption(x, x.eq(-1), SEED, decoder=model.cfg.decoder))
    options = {"teacher": torch.randn(1, 256, 16)} if model.cfg.refinement == "diffusion" else {}
    out = model(*rows, segment=32, group=4, **options)
    loss = (out[0] + out[1] + out[-1]).sum()
    observed = ArchiveTrace(model.cfg.kv_heads, model.cfg.dh)
    with observed:
        loss.backward()
    layers = 1 if family in RESEARCH or family in ("sparse", "hybrid") else 0
    size = 2 * model.cfg.kv_heads * model.cfg.dh * 4 * layers
    for op in ("aten::new_zeros", "aten::index_put"):
        assert observed.bytes[op] == size * sum(range(32, 257, 32))
        assert observed.peak[op] == size * 256 // 2


def test_dense_bias_constructor_and_counts():
    from long_audit.dense_bias import probe

    result = probe()
    assert result["native"] in ("native_ok", "native_subclass_conflict")
    assert result["counts"] == {"forward": 262144, "backward": 524288}


def test_dense_trace_rectangular_checkpoint_and_gradients():
    from unittest.mock import patch
    from controls import attention
    from long_audit.dense_bias import bias_only
    from training.execution import Trace

    net = make("dense")
    x = ids(256)
    rows = x, *controls.corruption(x, x.eq(-1), SEED)

    def result(trace=None):
        net.zero_grad(set_to_none=True)
        if trace is None:
            out = net(*rows, segment=32, group=4)
            out[0].sum().backward()
        else:
            with trace.section("forward"):
                out = net(*rows, segment=32, group=4)
            with trace.section("backward"):
                out[0].sum().backward()
        return out[0].detach(), [p.grad for p in net.parameters()]

    ref = result()
    traced = Trace(torch.device("cpu"))
    with patch.object(attention, "causal_lower_right", bias_only):
        actual = result(traced)
    torch.testing.assert_close(ref, actual, rtol=0, atol=0)
    # Two products per SDPA. The CPU math fallback computes every rectangular
    # score even where the causal bias subsequently masks it.
    expected = 4 * net.cfg.d_model * 32 * sum(range(32, 257, 32))
    assert traced.ops["forward"]["aten.bmm.float32"]["matrix_flops"] == expected
    assert traced.ops["backward"]["aten.bmm.float32"]["matrix_flops"] == 2 * expected

"""Matched AR controls on synthetic tokens and independent attention references."""

import math
from dataclasses import asdict

import pytest
import torch
from torch.nn import functional as F

import controls
from controls import attention, sparse


def phi64(x):
    return torch.cat((x.double().softmax(-1), (-x.double()).softmax(-1)), -1) * math.sqrt(
        x.size(-1) / 2
    )


def projected_inputs():
    torch.manual_seed(723)
    q = torch.randn(2, 4, 103, 8)
    k = torch.randn(2, 2, 103, 8)
    v = torch.randn_like(k)
    return q, k, v


@pytest.mark.parametrize("family", ["dense", "window", "linear"])
def test_explicit_causal_equivalence(family):
    q, k, v = projected_inputs()
    c = controls.preset("tiny", family, window=27, tile=11)
    query = torch.arange(q.size(2))
    distance = query[:, None] - query[None, :]
    ok = distance >= 0
    keys = k.repeat_interleave(2, 1)
    values = v.repeat_interleave(2, 1)
    if family == "linear":
        weight = (phi64(q) @ phi64(keys).transpose(-1, -2)) * ok
        expected = (weight @ values.double()) / weight.sum(-1, keepdim=True)
    else:
        if family == "window":
            ok = ok & (distance < c.window)
        scores = q.double() @ keys.double().transpose(-1, -2) / math.sqrt(c.dh)
        expected = scores.masked_fill(~ok, -torch.inf).softmax(-1) @ values.double()
    for cuts in ([0, 103], [0, 1, 24, 48, 50, 102, 103]):
        cache = None
        parts = []
        for lo, hi in zip(cuts, cuts[1:]):
            args = (q[:, :, lo:hi], k[:, :, lo:hi], v[:, :, lo:hi], cache)
            out, cache = (
                attention.linear(*args) if family == "linear" else attention.exact(*args, c)
            )
            if family == "window":
                assert cache.keys.size(2) == min(hi, c.window - 1)
            if family == "linear":
                assert cache.state.shape == (2, 1, 2, 16, 9)
            parts.append(out)
        torch.testing.assert_close(torch.cat(parts, 2).double(), expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("hybrid", [False, True])
def test_sparse_or_hybrid_against_token_reference(hybrid):
    q, k, v = projected_inputs()
    chosen = torch.tensor([[[-1, -1], [0, -1], [0, 2], [0, 3]]]).expand(2, -1, -1)
    selection = sparse.Selection(torch.arange(0, 8, 2), chosen, 0)
    gamma = torch.zeros(4, 8) if hybrid else None
    actual, _, _ = sparse.sparse(q, k, v, None, selection, gamma, True)
    key = k.repeat_interleave(2, 1)
    value = v.repeat_interleave(2, 1)
    t = torch.arange(103)
    page = t // 16
    pos = (t // 32) * 2
    visible = t[None, :] <= t[:, None]
    selected = (chosen[0, t // 32, :, None] == page).any(1)
    exact = visible & ((page >= pos[:, None] - 1) | selected)
    background = visible & ~exact
    logits = q.double() @ key.double().transpose(-1, -2) / math.sqrt(8)
    weights = logits.exp() * exact
    if hybrid:
        scale = math.exp(0.5) * (exact.sum(-1) / background.sum(-1).clamp_min(1)).clamp_max(1)
        weights = weights + (phi64(q) @ phi64(key).transpose(-1, -2)) * background * scale[:, None]
    expected = (weights @ value.double()) / weights.sum(-1, keepdim=True)
    torch.testing.assert_close(actual.double(), expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("family", controls.FAMILIES)
def test_packed_stream_replay_matches_gradients(family):
    torch.manual_seed(73)
    c = controls.preset("tiny", family)
    m = controls.build_model(asdict(c))
    ids = torch.randint(0, c.text_vocab, (2, 224))
    answers = torch.zeros_like(ids, dtype=torch.bool)
    answers[1, -3:] = True
    inputs = ids, *controls.corruption(ids, answers, 42)
    assert torch.equal(inputs[-1].sum((1, 2)), torch.tensor([224.0, 3.0]))
    expected = None
    for options in (dict(policy=(2, 48, 0)), dict(segment=64, group=2)):
        m.zero_grad(set_to_none=True)
        ce, route, mass, aux = m(*inputs, **options)
        assert not route.any() and not aux.any() and 0 <= mass <= 1
        (0.99 * ce[0] / 224 + 0.01 * ce[1] / 3).backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
        current = [ce.detach(), mass.detach()] + [p.grad.clone() for p in m.parameters()]
        if expected is None:
            expected = current
        else:
            for a, b in zip(current, expected, strict=True):
                torch.testing.assert_close(a, b, rtol=3e-4, atol=1e-5)


@pytest.mark.parametrize("family", controls.FAMILIES)
@torch.no_grad()
def test_prefix_isolation_partial_cache_and_generation(family):
    torch.manual_seed(942)
    c = controls.preset("tiny", family)
    m = controls.build_model(c).eval()
    ids = torch.randint(0, c.text_vocab, (2, 195))
    h, full = m.hidden_causal(ids)
    changed = ids.clone()
    changed[:, 130:] = (ids[:, 130:] + 1) % c.text_vocab
    h2, _ = m.hidden_causal(changed)
    torch.testing.assert_close(h[:, :131], h2[:, :131], atol=1e-6, rtol=1e-5)
    parts = []
    carry = None
    for sub in ids.split((1, 8, 22, 1, 4, 57, 6, 96), 1):
        y, carry = m.hidden_causal(sub, carry)
        parts.append(y)
    torch.testing.assert_close(h, torch.cat(parts, 1), atol=4e-6, rtol=1e-5)
    torch.testing.assert_close(full.last, carry.last, atol=4e-6, rtol=1e-5)
    if family in ("sparse", "hybrid"):
        assert torch.equal(full.index.buckets, carry.index.buckets)
        assert full.index.pending.size(1) == 3
        for layer in carry.layers:
            assert layer.keys.size(1) == 12
            assert layer.partial_k.size(2) == 3
    cache = m.commit(ids[:, :96])
    diag = {}
    first, generated, pages, _, next_state = m.predict(
        cache, prefix=ids[:, 96:123], return_state=True, diagnostics=diag
    )
    assert torch.equal(generated[:, :27], ids[:, 96:123])
    assert next_state.length == 128 and cache.length == 96
    torch.testing.assert_close(first, m.logits(h[:, 123]), atol=1e-6, rtol=1e-5)
    reference = m.commit(torch.cat((ids[:, :96], generated), 1))
    torch.testing.assert_close(next_state.last, reference.last, atol=5e-6, rtol=2e-5)
    if family in ("sparse", "hybrid"):
        assert torch.equal(pages, diag["selected"][:, 0])
        assert torch.equal(pages, reference.index.selected[:, 0])
        assert diag["candidates"].shape == (2, 1, 64)
        assert (pages < 5).all()


@pytest.mark.parametrize("family", ["sparse", "hybrid"])
@torch.no_grad()
def test_forced_read_applies_before_prediction(family):
    torch.manual_seed(842)
    net = controls.build_model(controls.preset("tiny", family))
    ids = torch.randint(96, (1, 128))
    state = net.commit(ids[:, :96])
    good = {"force": torch.tensor([[[0, 3]]])}
    custom = net.commit(ids[:, 96:], state, diagnostics=good)
    first, _, pages, _ = net.predict(custom, generate=False)
    assert torch.equal(pages, good["force"][:, 0])
    with pytest.raises(ValueError, match="interventions"):
        net.predict(state, generate=False, diagnostics=good)
    with pytest.raises(ValueError, match="forced"):
        net.commit(ids[:, 96:], state, diagnostics={"force": torch.tensor([[[0, 5]]])})
    _, _, read, _ = net.predict(state, generate=False, prefix=ids[:, 96:99], diagnostics=good)
    assert torch.equal(read, pages)
    assert first.isfinite().all()


def test_counts_and_tied_table():
    with torch.device("meta"):
        for size, target in (("200m", 199635840), ("1b", 1011708416)):
            for family in controls.FAMILIES:
                cfg = controls.preset(size, family)
                net = controls.build_model(cfg)
                assert abs(sum(net.owners().values()) / target - 1) < 0.02
                assert [k for k, p in net.named_parameters() if p.ndim and p.size(0) == 248320] == [
                    "table.weight"
                ]
                assert cfg.supervision == "none" and cfg.decoder == "ar"
    with pytest.raises(ValueError):
        controls.preset("tiny", decoder="diffusion")
    with pytest.raises(ValueError):
        controls.preset("tiny", window=1)

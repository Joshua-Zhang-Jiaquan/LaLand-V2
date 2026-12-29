"""Pointer tests with artificial IDs and supervised language targets only."""

import math
from dataclasses import asdict, replace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import architecture as a
from architecture import routing
from architecture.copy_read import CopyHead, CopyRead


def data(c, n=224):
    rng = torch.Generator().manual_seed(8192)
    ids = torch.randint(0, 14, (2, n), generator=rng)
    answers = ids.eq(-1)
    answers[1, -5:] = True
    return ids, *a.corruption(ids, answers, 47, decoder=c.decoder)


def test_direct_probability_duplicate_zero_padding_and_empty_support():
    torch.manual_seed(614)
    c = a.preset("tiny", copy_dim=64)
    head = CopyHead(c)
    h = torch.randn(2, 2, 32, c.d_model)
    logits = torch.randn(2, 2, 32, c.text_vocab)
    ids = torch.randint(3, (2, 2, 32))
    ids[0, 1, :5] = torch.tensor([0, 0, 1, 1, 1])
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[0, 0] = False
    valid[0, 1, 16:] = False
    ids[0, 1, 16:] = 0
    features = head.k(torch.randn(2, 2, 32, c.kv_heads * c.dh)) + head.source
    read = CopyRead(ids, features, valid)
    y = torch.randint(c.text_vocab, (2, 2, 32))
    y[..., 0:4] = torch.tensor([0, 1, 2, 3])
    terms = head.terms(h, read)
    probs = torch.zeros_like(logits)
    probs.scatter_add_(
        -1, ids.unsqueeze(2).expand_as(terms.pointer), terms.pointer.exp() * valid.unsqueeze(2)
    )
    expected = (
        terms.log_keep.exp()[..., None] * logits.softmax(-1)
        + terms.log_copy.exp()[..., None] * probs
    )
    observed = head.combine(logits, h, read, (slice(None), slice(None), slice(None)))
    torch.testing.assert_close(observed.exp(), expected, rtol=3e-6, atol=1e-7)
    torch.testing.assert_close(observed[0, 0], logits[0, 0].log_softmax(-1), rtol=0, atol=0)
    ce = F.cross_entropy(logits.flatten(0, 2), y.flatten(), reduction="none").view_as(y)
    target = head.loss(h, read, y, ce)
    torch.testing.assert_close(
        target, -expected.gather(-1, y[..., None]).squeeze(-1).log(), rtol=2e-6, atol=1e-6
    )
    target.sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in head.parameters())


@pytest.mark.parametrize(
    "arm",
    [
        dict(
            memory="gated",
            retrieval="indexed",
            supervision="both",
            refinement="deterministic",
            rounds=2,
            location="persistent",
        ),
        dict(
            decoder="ar",
            hierarchy=False,
            correction="evicted",
            resident_pages=5,
            refinement="diffusion",
            rounds=2,
        ),
        dict(retrieval="recent", memory="forget"),
    ],
)
def test_packed_streamed_copy_gradients_and_vocabulary_nll(arm):
    torch.manual_seed(451)
    c = a.preset("tiny", copy_dim=64, **arm)
    rows = data(c)
    ids, mask, t, weight = rows
    m = a.build_model(c)
    teacher = torch.randn(2, 224, c.d_model) if c.refinement == "diffusion" else None
    reference = None
    for options in (dict(policy=(1, 32, 0)), dict(segment=64, group=2)):
        m.zero_grad(set_to_none=True)
        result = m(*rows, teacher=teacher, **options)
        (result[0].mean() / 224 + 0.05 * result[1].mean() + 0.01 * result[3].mean()).backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all()
            for p in m.parameters()
            if p.requires_grad
        )
        assert m.copy_head.q.weight.grad.abs().sum() > 0
        assert m.copy_head.k.weight.grad.abs().sum() > 0
        assert m.copy_head.gate.weight.grad.abs().sum() > 0
        values = [r.detach().clone() for r in result] + [
            p.grad.clone() for p in m.parameters() if p.requires_grad
        ]
        if reference is None:
            reference = values
        else:
            for u, v in zip(reference, values, strict=True):
                torch.testing.assert_close(u, v, rtol=4e-4, atol=3e-6)
    with torch.inference_mode():
        x = ids.reshape(2, -1, 32)
        rot = m.rotation(x)
        plan, bank, *_ = m.prepare(x, rot, False, False)
        noisy = x if c.decoder == "ar" else x.masked_fill(mask, c.mask_id)
        h = m.denoise(noisy, t, rot, plan, bank)[0]
        selection = torch.ones_like(x, dtype=torch.bool)
        scores = m.score_slots(h, bank, selection)
        nll = F.cross_entropy(scores, x.flatten(), reduction="none").view_as(weight)
        torch.testing.assert_close((nll * weight).sum((1, 2)), reference[0], rtol=2e-6, atol=1e-5)
        for k in [0, 7, 31, 7]:
            one = m.score_slots(h, bank, k)
            assert one.shape == (2, 7, c.text_vocab)
            torch.testing.assert_close(one, scores.reshape(2, 7, 32, -1)[:, :, k])
        assert m.score_slots(h, bank, (0, 0, slice(0, 4))).shape == (4, c.text_vocab)
        assert m.score_slots(h, bank, (slice(None), 0, 3)).shape == (2, c.text_vocab)
        assert m.score_slots(h, bank, ~selection).shape == (0, c.text_vocab)


@pytest.mark.parametrize("decoder", ["ar", "diffusion"])
@torch.inference_mode()
def test_prefix_predictions_interventions_and_one_projection(decoder):
    torch.manual_seed(2491)
    c = a.preset(
        "tiny",
        copy_dim=64,
        decoder=decoder,
        retrieval="indexed",
        memory="gated",
        refinement="deterministic",
        rounds=2,
        location="persistent",
    )
    m = a.build_model(c).eval()
    ids = data(c)[0]
    seeds = [497, 725]
    state = m.commit(ids[:, :160], seeds=seeds)
    prompt = ids[:, 160:179]
    assert state.copy_ids.chunks[0].dtype == torch.int32
    with (
        patch.object(m.copy_head, "prepare", wraps=m.copy_head.prepare) as prep,
        patch.object(routing, "select", wraps=routing.select) as select,
        patch.object(m, "_pages", wraps=m._pages) as writes,
    ):
        out = m.predict(state, prefix=prompt, return_state=True, seed=seeds)
    assert select.call_count == prep.call_count == writes.call_count == 1
    assert torch.equal(out[1][:, :19], prompt)
    assert torch.equal(out[4].copy_ids.dense().flatten(1), torch.cat((ids[:, :160], out[1]), 1))
    assert out[0].isfinite().all()
    repeated = m.predict(state, prefix=prompt, generate=False, seed=seeds)
    torch.testing.assert_close(repeated[0], out[0], rtol=0, atol=0)
    random = m.predict(state, prefix=prompt, greedy=False, seed=seeds)
    assert torch.equal(random[1][:, :19], prompt)
    for suffix in [ids[:, 160:192], (ids[:, 160:192] + 17) % c.text_vocab]:
        blocks = suffix.view(2, 1, 32)
        rot = m.rotation(blocks, 160)
        plan, bank, _, _, _ = m.prepare(blocks, rot, False, False, state, seeds=seeds)
        noisy = prompt.new_full((2, 1, 32), c.mask_id)
        noisy[:, 0, :19] = prompt
        h = m.denoise(noisy, noisy.new_full((2, 1), 2), rot, plan, bank)[0]
        actual = m.score_slots(h, bank, (slice(None), 0, 19))
        torch.testing.assert_close(actual, out[0], rtol=2e-5, atol=2e-6)
    unmodified = m.prepare(blocks, rot, False, False, state, diagnostics={}, seeds=seeds)[1]
    shuffled = m.prepare(
        blocks, rot, False, False, state, diagnostics={"shuffle": True}, seeds=seeds
    )[1]
    assert torch.equal(
        shuffled[5].ids, unmodified[5].ids.unflatten(-1, (2, 16)).roll(7, -1).flatten(2)
    )
    assert torch.equal(shuffled[5].keys, unmodified[5].keys)
    assert torch.equal(shuffled[0], unmodified[0])
    disabled = m.prepare(
        blocks, rot, False, False, state, diagnostics={"no_sparse": True}, seeds=seeds
    )[1]
    assert not disabled[5].valid.any()
    torch.testing.assert_close(
        m.score_slots(h, disabled, 6), m.logits(h[:, :, 6]).log_softmax(-1), rtol=0, atol=0
    )
    torch.testing.assert_close(
        m.score_slots(h, bank, 6, copy=False), m.logits(h[:, :, 6]), rtol=0, atol=0
    )


@torch.inference_mode()
def test_no_pointer_history_and_strict_ablation():
    torch.manual_seed(862)
    c = a.preset("tiny", copy_dim=64, archive="host")
    m = a.build_model(c).eval()
    base = a.load_without_copy(c, m.state_dict())
    legacy = asdict(base.cfg)
    del legacy["copy_dim"]
    rescored = a.load_without_copy(legacy, base.state_dict())
    assert not any(k.startswith("copy_head.") for k in base.state_dict())
    assert base.copy_head is None and rescored.copy_head is None
    assert set(base.state_dict()) == set(rescored.state_dict())
    torch.testing.assert_close(
        m.predict(None, generate=False)[0], base.predict(None, generate=False)[0].log_softmax(-1)
    )
    ids = data(c)[0]
    state = base.commit(ids)
    assert state.copy_ids is None
    plain = base.predict(state)
    ablated = m.predict(m.commit(ids), diagnostics={"no_copy": True})
    for x, y in zip(plain, ablated, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    evicted = a.build_model(replace(c, correction="evicted", resident_pages=5)).eval().commit(ids)
    assert sum(x.size(1) for x in evicted.copy_ids.chunks) == 5
    with pytest.raises(ValueError):
        a.preset("tiny", copy_dim=1)
    with pytest.raises(ValueError):
        a.preset("tiny", copy_dim=64, retrieval="none")


def test_learns_unlabeled_source_positions_from_token_ce():
    # Only target language IDs reach loss(). No target position or evidence ID
    # enters the projection, serving API or pointer attention.
    torch.manual_seed(127)
    c = a.preset("tiny", copy_dim=64)
    head = CopyHead(c)
    opt = torch.optim.AdamW(head.parameters(), lr=0.1)
    h = torch.zeros(4, 1, 32, c.d_model)
    lm = torch.full((4, 1, 32), math.log(c.text_vocab))
    for i in range(23):
        src = torch.rand(4, 1, c.text_vocab).argsort(-1)[..., :32]
        y = src.roll(-5, -1)
        read = CopyRead(
            src,
            head.source[None, None].expand(4, 1, -1, -1),
            torch.ones_like(src, dtype=torch.bool),
        )
        if i == 22:
            logits = torch.zeros(4, 4, c.text_vocab)
            scores = head.combine(logits, h, read, (slice(None), 0, slice(0, 4)))
            assert torch.equal(scores.argmax(-1), y[:, 0, :4])
        else:
            opt.zero_grad(set_to_none=True)
            head.loss(h, read, y, lm)[..., :4].mean().backward()
            opt.step()

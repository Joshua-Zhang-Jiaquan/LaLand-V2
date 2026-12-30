"""Generated rows only, no evaluation or training assets."""

from dataclasses import asdict, replace
from unittest.mock import patch

import pytest
import torch

import architecture
from architecture import lexical
from cycle_two.model import ARMS, Config, Model, preset
from iterative.local import LocalMixer


def make(arm):
    torch.manual_seed(37)
    return Model(preset(arm, "tiny"))


@pytest.mark.parametrize("size,total", [("200m", 200671489), ("1b", 994343201)])
def test_size_and_hierarchy(size, total):
    with torch.device("meta"):
        for arm in ARMS:
            c = preset(arm, size)
            model = Model(Config(**asdict(c)))
            assert isinstance(model.encoder[0], LocalMixer)
            assert len(model.encoder) == 1 + (c.encoder_layers if c.hierarchy else 0)
            assert len(model.body) == c.denoiser_layers + (0 if c.hierarchy else c.encoder_layers)
            owners = model.owners()
            assert bool(owners["H"]) == arm.startswith("H")
            assert sum(owners.values()) == sum(p.numel() for p in model.parameters()) == total
    with pytest.raises(ValueError):
        replace(c, local_window=128)


@pytest.mark.parametrize("arm", ARMS)
def test_gradients_packed_bf16_and_streamed_replay(arm):
    m = make(arm)
    ids = torch.randint(96, (1, 160))
    args = architecture.corruption(ids, torch.zeros_like(ids), 51, decoder="ar")
    teacher = torch.randn(1, 160, 32, requires_grad=True) if m.cfg.teacher_supervision else None

    def step(ck, packed, target):
        m.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False, enabled=packed):
            ce, _, _, aux = m(
                ids,
                *args,
                teacher=target,
                ck=ck,
                seeds=851,
                segment=64,
                group=1,
                policy=(1, 64, 0) if packed else None,
            )
            cost = ce.mean() / ids.numel() + aux.mean() * 0.01
        cost.backward()
        grads = {}
        for n, p in m.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), n
                grads[n] = p.grad
        assert grads["refiner.gates.weight"].abs().sum(dim=1).min() > 0
        return ce.detach(), aux.detach(), grads

    a = step(False, False, teacher)
    b = step(True, False, teacher)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    ce, aux, _ = step(True, True, teacher)
    if teacher is not None:
        alt, other, _ = step(True, True, -teacher)
        assert teacher.grad is None and torch.equal(ce, alt) and not torch.equal(aux, other)


@pytest.mark.parametrize("arm", ["F2", "H2", "HD"])
@torch.no_grad()
def test_strict_prefix_and_single_lookup(arm):
    m = make(arm).eval()
    ids = torch.randint(96, (1, 320))
    past = m.commit(ids[:, :288])
    with patch.object(lexical, "lookup", wraps=lexical.lookup) as lookup:
        pred = m.predict(past, prefix=ids[:, 288:305], generate=False)[0]
        assert lookup.call_count == 1 and not lookup.call_args.kwargs["skip"]

    def packed(row):
        x = row.view(1, 10, 32)
        rot = m.rotation(x)
        plan, bank, *_ = m.prepare(x, rot, training_labels=False)
        h = m.denoise(x, None, rot, plan, bank)[0]
        return m.score_slots(h, bank, (slice(None), 9, 17))

    alt = ids.clone()
    alt[:, 305:] = (alt[:, 305:] + 1) % 96
    assert torch.equal(packed(ids), packed(alt))
    torch.testing.assert_close(pred, packed(ids), atol=2e-6, rtol=1e-5)
    assert past.keys.size(1) == 18
    with patch.object(lexical, "lookup", wraps=lexical.lookup) as lookup:
        *_, next_state = m.predict(past, prefix=ids[:, 288:319], return_state=True)
        assert lookup.call_count == 2 and lookup.call_args.kwargs["skip"]
        assert next_state.keys.size(1) == 20


@torch.no_grad()
def test_feedback_changes_posterior_and_fixed_query_matches_disable():
    m = make("H2").eval()
    ids = torch.randint(96, (1, 192))
    past = m.commit(ids)
    y = torch.full((1, 1, 32), 99, dtype=torch.long)
    rot = m.rotation(y, 192)

    def prepare(model, **diag):
        return model.prepare(y, rot, False, False, past, diagnostics=diag, read_only=True)

    plan, bank, *_ = prepare(m)
    disabled = prepare(m, no_feedback=True)
    fixed = prepare(make("HF").eval())
    assert torch.equal(disabled[0], fixed[0])
    assert torch.equal(disabled[1][5].bias, fixed[1][5].bias)
    assert not torch.equal(disabled[1][5].bias, bank[5].bias)
    assert not torch.equal(plan, disabled[0])
    assert torch.equal(prepare(make("HT").eval())[0], plan)
    assert len(prepare(m, no_copy=True)[1]) == 5
    assert torch.equal(prepare(m, no_copy=True)[0], plan)
    assert torch.equal(
        prepare(m, no_memory=True)[0], prepare(m, no_linear=True, no_sparse=True, no_copy=True)[0]
    )
    forced = torch.tensor([[[2, -1]]])
    _, bank, chosen, *_ = prepare(m, force=forced)
    assert torch.equal(chosen, forced)
    h = torch.randn_like(plan)
    pointer = m.copy_head.terms(h, bank[5]).pointer.exp()
    assert not pointer[..., 16:].any()
    assert torch.allclose(pointer.sum(-1), torch.ones_like(pointer[..., 0]))
    zero = bank[5]._replace(bias=torch.zeros_like(bank[5].bias))
    assert not torch.equal(pointer, m.copy_head.terms(h, zero).pointer.exp())
    targets = ids[:, 32:64].view(1, 1, 32)
    vocab = -m.logits(h).log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1)
    loss = m.copy_head.loss(h, bank[5], targets, vocab)
    logits = m.score_slots(h, bank, torch.ones_like(targets, dtype=torch.bool))
    expected = -logits.gather(-1, targets.view(-1, 1)).view_as(loss)
    torch.testing.assert_close(loss, expected, atol=1e-6, rtol=1e-5)

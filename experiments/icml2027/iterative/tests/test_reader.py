"""Independent tokenwise references and synthetic update checks for the Round A reader."""

from dataclasses import asdict, dataclass, replace
from unittest.mock import patch

import model as block
import pytest
import torch
from architecture import memory
from architecture.archive import Pages
from architecture.config import ModelConfig, preset
from architecture.refinement import Refinement
from iterative import reader
from iterative.reader import Reader, linear_read, slot_read


@dataclass(frozen=True)
class Spec(ModelConfig):
    query_mode: str = "evolving"
    evidence_readout: str = "pooled"
    latent_noise: float = 0.0
    teacher_supervision: bool = False


def spec(**kwargs):
    settings = preset("tiny", refinement="deterministic", rounds=2)
    return replace(Spec(**asdict(settings)), **kwargs)


def inputs(c, batch=2, blocks=4):
    keys = torch.randn(batch, blocks * 2, c.kv_heads, 16, c.dh, requires_grad=True)
    values = torch.randn_like(keys, requires_grad=True)
    pos = torch.arange(0, blocks * 2, 2)
    selected = (pos[:, None] - torch.tensor([2, 4])).clamp_min(-1).expand(batch, -1, -1)
    scan = memory.scan(block.state_of(keys, values), None, None)
    bank = memory.partition(scan, pos, selected, Pages((keys,)), Pages((values,)), "surviving")
    plan = torch.randn(batch, blocks, 32, c.d_model)
    return plan, bank, keys, values


def features(x):
    return torch.cat([x.softmax(-1), (-x).softmax(-1)], -1) * (x.size(-1) / 2) ** 0.5


def test_fp64_exclusion_outputs_and_gradients():
    torch.manual_seed(3)
    c = spec()
    _, bank, k, v = inputs(c)
    state, keys, values, valid, counts = bank
    q = torch.randn(2, 4, c.kv_heads, 32, c.dh, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        linear = linear_read(q, state, counts)
        exact = slot_read(q, keys, values, valid)
    assert linear.dtype == exact.dtype == torch.float32
    expected = [[], []]
    for i, qi in enumerate(q.double().unbind(1)):
        for sparse in (False, True):
            pages = [p for p in range(2 * i) if ((2 * i - p) in (1, 2, 4)) == sparse]
            if not pages:
                expected[sparse].append(torch.zeros_like(qi))
                continue
            kk, vv = [x.double()[:, pages].transpose(1, 2).flatten(2, 3) for x in (k, v)]
            if sparse:
                weights = ((qi @ kk.transpose(-1, -2)) / c.dh**0.5).softmax(-1)
            else:
                score = features(qi) @ features(kk).transpose(-1, -2)
                weights = score / score.sum(-1, keepdim=True)
            expected[sparse].append(weights @ vv)

    for observed, rows in zip((linear, exact), expected, strict=True):
        oracle = torch.stack(rows, dim=1)
        torch.testing.assert_close(observed.double(), oracle, atol=2e-6, rtol=2e-5)
        probe = torch.randn_like(observed)
        grads = torch.autograd.grad((observed * probe).sum(), (q, k, v), retain_graph=True)
        refs = torch.autograd.grad((oracle * probe).sum(), (q, k, v))
        for a, b in zip(grads, refs, strict=True):
            torch.testing.assert_close(a, b, atol=4e-6, rtol=2e-5)


def test_empty_mass_zero_gradient_even_with_residual_numerator():
    q = torch.randn(2, 1, 1, 32, 8, requires_grad=True)
    state = torch.randn(2, 1, 1, 16, 9)
    state[0, ..., -1] = 0.0
    state[1, ..., -1] = 1.0
    state.requires_grad_()
    result = linear_read(q, state, torch.tensor([[16], [0]]))
    result.sum().backward()
    for value in (result, q.grad, state.grad):
        assert torch.equal(value, torch.zeros_like(value))


@pytest.mark.parametrize("readout", ["pooled", "slots"])
def test_feedback_switch_holds_query_fixed_without_removing_reads(readout):
    torch.manual_seed(11)
    c = spec(evidence_readout=readout)
    plan, bank, *_ = inputs(c)
    initial = [x.clone() for x in bank]
    args = plan, bank, None, None, None, 0, None
    evolving = Reader(c)
    fixed = Reader(replace(c, query_mode="fixed"))
    fixed.load_state_dict(evolving.state_dict())
    with patch.object(reader, "linear_read", wraps=linear_read) as reads:
        live = evolving(*args)[0]
        assert reads.call_count == 2
        assert not torch.equal(*[call.args[0] for call in reads.call_args_list])
        reads.reset_mock()
        disabled = evolving(*args, feedback=False)[0]
        assert reads.call_count == 2
        assert torch.equal(*[call.args[0] for call in reads.call_args_list])
    assert not torch.equal(live, disabled)
    assert torch.equal(disabled, fixed(*args)[0])
    token = reader.feedback_enabled.set(False)
    try:
        assert torch.equal(disabled, evolving(*args)[0])
    finally:
        reader.feedback_enabled.reset(token)
    assert torch.equal(evolving(*args, rounds=1)[0], fixed(*args, rounds=1)[0])
    assert all(torch.equal(old, new) for old, new in zip(initial, bank, strict=True))


@pytest.mark.parametrize("diffusion", [True, False])
def test_teacher_isolation_absolute_noise_offsets_and_gradients(diffusion):
    torch.manual_seed(29)
    c = spec(
        refinement="diffusion",
        latent_noise=float(diffusion),
        teacher_supervision=True,
    )
    plan, bank, *_ = inputs(c)
    model = Reader(c)
    target = torch.randn_like(plan, requires_grad=True)
    live, _, _, aux = model(plan, bank, None, None, [11, 12], 0, target)
    other, _, _, other_aux = model(plan, bank, None, None, [11, 12], 0, -target)
    assert torch.equal(live, other)
    assert not torch.equal(aux, other_aux)
    tail = tuple(x[:, 2:] for x in bank)
    replay = model(plan[:, 2:], tail, None, None, [11, 12], 2, None)[0]
    torch.testing.assert_close(live[:, 2:], replay, atol=2e-6, rtol=1e-5)
    changed = model(plan, bank, None, None, [11, 13], 0, None)[0]
    assert torch.equal(live[0], changed[0])
    assert torch.equal(live[1], changed[1]) != diffusion
    (live.square().mean() + aux.mean()).backward()
    assert target.grad is None
    for p in model.parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0


def test_projection_only_has_no_extra_reads_and_untied_initialization_matches():
    c = spec(query_mode="projection", tied=False)
    base = Refinement(replace(c, tied=True))
    net = Reader.from_baseline(c, base)
    plan, bank, *_ = inputs(c)
    with patch.object(reader, "linear_read", side_effect=AssertionError):
        out = net(plan, bank, None, None, None, 0, None)[0]
    out.square().mean().backward()
    for a, b, orig in zip(
        net.cells[0].parameters(),
        net.cells[1].parameters(),
        base.cells[0].parameters(),
        strict=True,
    ):
        assert a is not b and torch.equal(a, orig) and torch.equal(b, orig)
        assert a.grad is not None and b.grad is not None


def test_noiseless_teacher_control_matches_unsupervised_live_prediction():
    torch.manual_seed(42)
    c = spec()
    a4 = Reader(c)
    a7 = Reader(replace(c, refinement="diffusion", teacher_supervision=True))
    a7.load_state_dict(a4.state_dict(), strict=True)
    plan, bank, *_ = inputs(c)
    args = plan, bank, None, None, 42, 0
    plain, _, _, no_aux = a4(*args, None)
    supervised, _, _, aux = a7(*args, torch.randn_like(plan))
    assert torch.equal(plain, supervised)
    assert (no_aux == 0).all() and (aux > 0).all()

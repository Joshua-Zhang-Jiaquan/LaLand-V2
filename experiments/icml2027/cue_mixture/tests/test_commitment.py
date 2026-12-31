"""Exact support, chronology, dense greedy parity and source mass isolation."""

import math

import pytest
import torch

from adaptive_postings.unigram import reader as adaptive
from architecture.copy_read import Terms
from cycle_four import model
from cue_mixture import commitment, decode, source
from evaluation import linked
from one_index.tests.test_reader import tokens
from relay_alignment import reader


def test_absent_observation_eliminates_proposal():
    ids = torch.arange(32)
    ids[31] = 1
    valid = torch.ones_like(ids, dtype=torch.bool)
    regular = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    logits = torch.zeros(4, 32, requires_grad=True)
    term = Terms(logits.log_softmax(-1), None, None)
    y = torch.tensor([1, 82, 3, 1])
    p = commitment.pointer_logp(term, ids, valid, y)
    torch.testing.assert_close(p.exp(), torch.tensor([2.0, 0.0, 1.0, 2.0]) / 32)
    seq, total = commitment.cost(regular, term, ids, valid, y)
    torch.testing.assert_close(seq.sum(), total)
    torch.testing.assert_close(total, regular.sum() + math.log(2))
    torch.testing.assert_close(seq[2:], regular[2:])
    seq.sum().backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))
    torch.testing.assert_close(regular.grad, torch.ones_like(regular))


def test_bias_cross():
    torch.manual_seed(73)
    raw = torch.randn(3, 1, 32, 32)
    bias = torch.randn_like(raw)
    group = Terms(
        (raw + bias).log_softmax(-1),
        torch.rand_like(raw[..., 0]),
        torch.rand_like(raw[..., 0]),
    )
    variants = source.conditions(group, bias)
    assert variants["intermediate"] is group
    for k, v in variants.items():
        assert v.log_keep is group.log_keep and v.log_copy is group.log_copy
        expect = raw if k.startswith("unbiased") else raw + bias
        if k.endswith("second"):
            expect = expect.clone()
            expect[..., :16] = -torch.inf
        torch.testing.assert_close(expect.softmax(-1), v.pointer.exp())


def setup(arm):
    torch.manual_seed(17)
    m = model.make(arm, "tiny").eval()
    x = tokens()
    with torch.no_grad():
        variant = adaptive.view(m)
        live, _ = linked._read(variant, m.commit(x[:, :192]), 42, "learned")
        eligible, cue = reader.propose(live[2])
        assert eligible.item()
    return m, live, reader.substitute(live, cue), x


@pytest.mark.parametrize("arm", ["F1", "F2"])
@torch.inference_mode()
def test_dense_commitment_own_prefix(arm):
    m, live, other, x = setup(arm)
    data = commitment.generate(m, live)
    for mode in commitment.MODES:
        y = x.new_full((1, 1, 32), m.cfg.mask_id)
        weights = torch.tensor([0.5, 0.5], dtype=torch.float64)
        for k in range(4):
            normal = m.denoise(y, y.new_ones((1, 1)), *live)[0]
            base = m.score_slots(normal, live[2], (0, 0, k)).double().softmax(-1)
            b = live if mode == "literal" else other
            h = m.denoise(y, y.new_ones((1, 1)), *b)[0]
            read = b[2][5]
            terms = m.copy_head.terms(h, read)
            ptr = torch.zeros_like(base).scatter_add_(
                0, read.ids[0, 0], terms.pointer[0, 0, k].double().softmax(-1)
            )
            p = torch.stack([base, ptr])
            dense = weights @ p
            emitted = int(dense.argmax())
            assert data[mode]["ids"][k] == emitted
            assert abs(data[mode]["probabilities"][k] - float(dense[emitted])) < 2.0e-5
            if mode != "fixed_commitment":
                weights = weights * p[:, emitted]
                weights /= weights.sum()
            y[0, 0, k] = emitted
    for n in (3, 4):
        target = x[0, 192 : 192 + n]
        result = source.score(m, live, target)
        for key, bundle in (("actual", live), ("intermediate", other)):
            old = linked._score(m, bundle, 42, target, None)
            row = result["values"][key]
            assert row["exact"] == old["exact"] and row["first"] == old["first"]
            for field in ("first_nll", "causal_nll"):
                assert abs(row[field] - old[field]) < 1.0e-5
        assert (
            result["values"]["commitment"]["first"]
            == result["values"]["fixed_commitment"]["first"]
        )


def test_gradient_for_whole_blocks():
    m, live, other, x = setup("F2")
    y = live[2][5].ids.clone()
    h = m.denoise(y, y.new_ones((1, 1)), *live)[0]
    ce = torch.nn.functional.cross_entropy(
        m.logits(h.flatten(0, 2)), y.flatten(), reduction="none"
    ).view_as(y)
    got = commitment.full_blocks(m, h, live[2][5], y, ce)
    # Explicit product of the two dense distributions.
    a = m.score_slots(h, live[2], (0, 0, slice(None))).double().softmax(-1)
    alt = m.denoise(y, y.new_ones((1, 1)), *other)[0]
    address = other[2][5]
    b = m.copy_head.terms(alt, address).pointer[0, 0].double().softmax(-1)
    full = torch.zeros_like(a).scatter_add_(1, address.ids[0, 0].expand(32, -1), b)
    sel = (torch.arange(32), y.flatten())
    expected = -((a[sel].prod() + full[sel].prod()) / 2).log()
    torch.testing.assert_close(
        got.double().squeeze(), expected, rtol=1.0e-5, atol=1.0e-5
    )
    params = (m.copy_head.q.weight, m.copy_head.shift.weight)
    first = torch.autograd.grad(got, params, retain_graph=True)
    second = torch.autograd.grad(expected, params)
    for p, q in zip(first, second, strict=True):
        assert torch.isfinite(p).all()
        torch.testing.assert_close(p, q, atol=2.0e-4, rtol=2.0e-4)

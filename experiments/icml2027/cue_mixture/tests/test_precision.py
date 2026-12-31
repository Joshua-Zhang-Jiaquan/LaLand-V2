"""Rounding, causal truncation and independent four-slot mixture generation."""

import math
from types import SimpleNamespace

import torch

from adaptive_postings.unigram import reader as adaptive
from architecture.copy_read import Terms
from cue_mixture import block_loss, heads, losses, decode
from cycle_four import model
from evaluation import linked
from one_index.tests.test_reader import tokens
from relay_alignment import reader


def test_keep_tie():
    raw = torch.tensor([[-0.8393297791481018, -0.839329719543457, -1.9951000213623047]])
    read = SimpleNamespace(
        ids=torch.full((1, 1, 32), 2, dtype=torch.long),
        valid=torch.ones(1, 1, 32, dtype=torch.bool),
    )
    terms = Terms(
        torch.full((1, 32), -math.log(32)),
        torch.tensor([math.log(0.8)]),
        torch.tensor([math.log(0.2)]),
    )
    choice, score = heads.choose(raw, read, terms)
    assert raw.argmax() == 1 and choice.item() == 0
    assert score.item() == float(raw[0, 0] + terms.log_keep)


def test_large_finite_tie():
    for method in (block_loss, losses):
        z = torch.full((3, 1, 2), float(2**25), requires_grad=True)
        method(z).sum().backward()
        torch.testing.assert_close(z.grad, torch.full_like(z, 0.5))


@torch.inference_mode()
def test_emitted_probabilities_and_masked_tails():
    torch.manual_seed(42)
    m = model.make("F2", "tiny").eval()
    m.copy_head.reliability.bias.fill_(0.8)
    m.copy_head.gate.bias.fill_(1.0)
    variant = adaptive.view(m)
    x = tokens()
    primary, _ = linked._read(variant, m.commit(x[:, :192]), 42, "learned")
    eligible, cue = reader.propose(primary[2])
    assert eligible.item()
    alt = reader.substitute(primary, cue)
    data = decode.generate(m, primary)
    for mode in ("fixed", "posterior"):
        y = x.new_full((1, 1, 32), m.cfg.mask_id)
        weights = torch.ones(2, dtype=torch.float64) / 2
        for slot in range(4):
            probs = []
            for b in (primary, alt):
                h = m.denoise(y, y.new_ones((1, 1)), *b)[0]
                p = m.score_slots(h, b[2], (0, 0, slot)).double().softmax(-1)
                probs.append(p)
            probs = torch.stack(probs, 0)
            full = weights @ probs
            token = int(full.argmax())
            assert token == data[mode]["ids"][slot]
            assert abs(full[token].item() - data[mode]["probabilities"][slot]) < 1.0e-5
            y[0, 0, slot] = token
            if mode == "posterior":
                weights *= probs[:, token]
                weights /= weights.sum()
    for n in (3, 4):
        z = x[:, 192:224].clone().reshape(1, 1, 32)
        a = decode.observe(m, primary, z)[1][..., :n, :]
        z[..., n:] = 0
        b = decode.observe(m, primary, z)[1][..., :n, :]
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(losses(b).sum(-1), block_loss(a))

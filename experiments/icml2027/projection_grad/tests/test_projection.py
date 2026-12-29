"""No corpus, external weights, scheduler or GPU required."""

from collections import Counter

import pytest
import torch
from architecture import vocabulary
from torch.nn import functional as F

from projection_grad import compare
from projection_grad.candidate import _CastAndPad
from projection_grad.trace import trace
from stream_cast import replay


@pytest.mark.parametrize("rows,width,pad", [(3, 2, 1), (17, 11, 3), (96, 16, 4)])
def test_gradient_storage(rows, width, pad):
    master = torch.zeros(rows + pad, width, requires_grad=True)
    payload = master[:rows].detach().bfloat16()
    witness = Counter()
    grads = []
    for sign in (1, -1):
        incoming = torch.arange(width * rows).view(width, rows).bfloat16().t()
        incoming.mul_(sign)
        out = _CastAndPad.apply(master.view_as(master), payload, witness)
        assert out.data_ptr() == payload.data_ptr()
        (g,) = torch.autograd.grad(out, master, incoming)
        assert g.is_contiguous() and master.grad is None
        replay.exact(torch.cat((incoming.float(), torch.zeros(pad, width))), g, "prefix")
        grads.append(g)
    assert witness["backward"] == 2 and grads[0].data_ptr() != grads[1].data_ptr()


def contributions(padded):
    master = torch.zeros(13, 2, requires_grad=True)
    payload = master[:10].detach().bfloat16()
    outputs, weights = [], []
    # Interleave two uses of the tied embedding with three separate CE edges.
    # Column 0 loses the small contribution in BF16. Column 1 stresses FP32 order.
    for i, values in enumerate(((4096, 2**24), (0.5, 1), (-4096, -(2**24)))):
        if i < 2:
            e = F.embedding(torch.tensor([0, 0, 9, 10, 12]), master)
            outputs.append(e)
            weights.append(torch.full_like(e, (i + 1) / 4))
        outputs.append(
            _CastAndPad.apply(master.view_as(master), payload, Counter())
            if padded
            else vocabulary.view((master[:10], payload))
        )
        weights.append(torch.tensor(values, dtype=torch.bfloat16).expand_as(payload))
    torch.autograd.backward(outputs, weights)
    return master.grad


def test_order_and_tied_tail():
    expected = contributions(False)
    assert expected[1, 0] == 0.5 and expected[0, 0] == 2.0
    assert expected[10, 0] == expected[12, 0] == 0.75 and expected[11, 0] == 0
    replay.exact(expected, contributions(True), "mixed signs and repeated embedding IDs")


def test_wrong_cache():
    w = torch.zeros(10, 5, requires_grad=True)
    for x in (w[:8].bfloat16(), w[:8].detach(), w.detach().bfloat16()):
        with pytest.raises(ValueError, match="detached BF16 prefix"):
            _CastAndPad.apply(w.view_as(w), x, Counter())


@pytest.mark.parametrize("case", ["lexical", "control"])
def test_streamed_gradients_before_clip(case):
    torch.manual_seed(19)
    base, trial, _ = compare.pair(case)
    for sparse in (False, True):
        row = replay.sample(base.cfg, 23, sparse)
        ref, casts, counts = replay.run(base, row, True)
        start = trial.witness["backward"]
        got, observed, trial_counts = replay.run(trial, row, True)
        assert trial.witness["backward"] - start == counts.forward > 0
        assert counts == trial_counts and casts == observed == [1, 0]
        replay.exact(ref, got, "row outputs")
        replay.exact(replay.gradients(base), replay.gradients(trial), "accumulated gradients")


def test_observed_cpu_lowering():
    report = trace()
    assert report["expected_eager_pattern"], report

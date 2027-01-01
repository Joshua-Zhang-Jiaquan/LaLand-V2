"""Generated CPU fixtures only. Run with OMP_NUM_THREADS=MKL_NUM_THREADS=1."""

from math import isfinite
from unittest.mock import patch

import pytest
import torch

from cycle_four import model
from endpoint_correction import score
from iterative.reader import feedback_enabled


def _fixture(arm="F2", width=4096):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        net = model.make(arm, "tiny").eval()
        # Include repeated symbols, a remote duplicate and a non-negligible copy gate.
        seq = torch.randint(0, 24, (1, width))
        seq[:, -272:] = seq[:, 64:336]
        with torch.no_grad():
            net.copy_head.gate.bias.zero_()
    return net, seq


@pytest.mark.parametrize(("arm", "width"), [("F2", 16384), ("H2", 4096)])
def test_fresh_history_exact_and_reuse(arm, width):
    net, seq = _fixture(arm, width)
    saved = seq.clone()
    expected = {m + suffix for m in score.MODES for suffix in ("", "_no_pointer")}
    raw = net.logits

    def observe(h):
        assert torch.is_inference_mode_enabled() and torch.is_autocast_enabled("cpu")
        assert torch.get_autocast_dtype("cpu") == torch.bfloat16
        assert not torch.is_autocast_cache_enabled() and h.size(0) == 64
        return raw(h)

    with (
        patch.object(net, "commit", wraps=net.commit) as commit,
        patch.object(net, "denoise", wraps=net.denoise) as denoise,
        patch.object(net, "logits", side_effect=observe) as logits,
        patch.object(net.copy_head, "combine", wraps=net.copy_head.combine) as combine,
        patch.object(
            net.refiner.query, "forward", wraps=net.refiner.query.forward
        ) as query,
    ):
        values = score.measure(net, seq)
        assert commit.call_count == 1 and torch.equal(
            commit.call_args.args[0], seq[:, :-256]
        )
        assert query.call_count == 3  # two live queries and one with feedback bypassed
        assert (
            denoise.call_count == 2
            and logits.call_count == 8
            and combine.call_count == 16
        )
    assert values.keys() == expected and all(
        type(v) is float and isfinite(v) for v in values.values()
    )
    assert values["live_no_pointer"] == values["state_only_no_pointer"]
    assert values["bias_only_no_pointer"] == values["neither_no_pointer"]
    assert values["live"] != values["neither"]
    with patch.object(net, "commit", wraps=net.commit) as commit:
        assert score.measure(net, seq, audit=True) == values
        assert commit.call_count == 5  # one shared computation plus four direct replays
    assert torch.equal(seq, saved) and not net.refiner._forward_hooks
    assert all(p.grad is None for p in net.parameters())


def test_reject_wrong_feedback_bypass_and_remove_hook():
    net, seq = _fixture()
    forward = net.refiner.forward

    def perturbed(*args, **kwargs):
        (plan, bias), *rest = forward(*args, **kwargs)
        # A common offset need not affect softmax. Check the actual reader output.
        if not feedback_enabled.get():
            bias = bias + 1.0
        return ((plan, bias), *rest)

    with patch.object(net.refiner, "forward", side_effect=perturbed):
        with pytest.raises(ValueError, match="no_feedback"):
            score.measure(net, seq, audit=True)
    assert not net.refiner._forward_hooks and feedback_enabled.get()


def test_direct_no_pointer_bias_leak_is_rejected():
    net, seq = _fixture()
    slots = net.score_slots

    def corrupt(*args, **kwargs):
        result = slots(*args, **kwargs)
        if not kwargs["copy"] and net.refiner._forward_hooks:
            result[:, -1] = 100.0
        return result

    with patch.object(net, "score_slots", side_effect=corrupt):
        with pytest.raises(ValueError, match="pointer bias leaked"):
            score.measure(net, seq, audit=True)
    assert not net.refiner._forward_hooks


def test_guards_before_commit():
    net, seq = _fixture()
    with patch.object(net, "commit", side_effect=AssertionError("unexpected prefill")):
        for invalid in (
            seq[0],
            seq.int(),
            seq[:, :-32],
            seq.expand(2, -1),
            torch.full_like(seq, -1),
            torch.full_like(seq, net.cfg.text_vocab),
        ):
            with pytest.raises(ValueError):
                score.measure(net, invalid)
        with pytest.raises(ValueError):
            score.measure(net, seq, audit=1)
        net.eval()
        net.refiner.train()
        with pytest.raises(ValueError):
            score.measure(net, seq)
    with pytest.raises(ValueError):
        score.measure(_fixture("F1")[0], seq)

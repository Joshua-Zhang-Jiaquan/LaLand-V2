"""No checkpoints or corpus required."""

from unittest.mock import patch

import pytest
import torch

from cycle_four.model import make
from iterative.reader import feedback_enabled
from refinement_trial.switch import capture, validate


def net(arm="F2"):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(913)
        return make(arm, "tiny").eval().requires_grad_(False)


def fake_segment(net, n):
    # These are independent forward preparations. The real experiment supplies past state.
    x = torch.arange(n).remainder(96).reshape(1, -1, 32)
    plan, bank, *_ = net.prepare(x, net.rotation(x), False, False, None)
    return plan, bank[5].bias


@torch.no_grad()
def test_trial_switches_exact_on_generated_sequences():
    source = net()
    expected = fake_segment(source, 1024)
    results = {}
    for mode in ("intact", "single", "disabled"):
        with capture(source, mode, 4096) as observed:
            with pytest.raises(ValueError, match="incomplete pass"):
                observed.receipt()
            results[mode] = [fake_segment(observed, n) for n in (1024, 1024, 1024, 768, 256, 256)]
        assert observed.receipt() == dict(mode=mode, calls=6, query_calls=12 if mode=="intact" else 6,
                                          blocks=136)
        with pytest.raises(ValueError, match="invalid causal preparation"):
            fake_segment(observed, 32)
        assert feedback_enabled.get()
    for a, b in zip(expected, results["intact"][0], strict=True):
        assert torch.equal(a, b)
    for a, b in zip(results["single"], results["disabled"], strict=True):
        assert all(torch.equal(m, n) for m, n in zip(a, b, strict=True))
    assert all(not torch.equal(m, n) for m, n in zip(expected, results["single"][0], strict=True))
    assert all(torch.equal(a, b) for a, b in zip(expected, fake_segment(source, 1024), strict=True))


@torch.no_grad()
def test_rejects_incomplete_pass_and_unexpected_calls_and_cleans_up():
    x = net()
    with pytest.raises(ValueError, match="incorrect input"):
        with capture(x, "intact", 4096) as wrapper:
            fake_segment(wrapper, 32)
    with pytest.raises(ValueError, match="already observed"):
        with capture(x, "intact", 4096), capture(x, "intact", 4096):
            pass
    with pytest.raises(ValueError, match="wrong query count"):
        with capture(x, "single", 4096) as wrapper:
            with patch.object(x.refiner, "forward", return_value=None):
                fake_segment(wrapper, 32)
    with pytest.raises(RuntimeError, match="stop"):
        with capture(x, "intact", 16384):
            raise RuntimeError("stop")
    assert not x.refiner.query._forward_hooks and not x.refiner._forward_pre_hooks
    assert not x.refiner._forward_hooks and feedback_enabled.get()
    for invalid in (net("H2"), net("F1"), x.train()):
        with pytest.raises(ValueError, match="expected frozen"):
            with capture(invalid, "intact", 4096):
                pass


def test_receipt_distinguishes_suffix_probe_and_context():
    sample = dict(mode="single", calls=18, query_calls=18, blocks=520)
    validate(sample, "single", 16384)
    for wrong in ({"mode":"disabled"}, {"calls":18.0}, {"blocks":512}, {"query_calls":36}):
        with pytest.raises(ValueError):
            validate({**sample, **wrong}, "single", 16384)
    for width in (4096, 16384):
        with pytest.raises(ValueError):
            validate(sample, "single", width, check=False)

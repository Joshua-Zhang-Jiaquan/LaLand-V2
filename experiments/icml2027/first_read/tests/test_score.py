"""Generated CPU fixtures for the single-query deployment control."""

from unittest.mock import patch

import pytest
import torch

from cycle_four import model
from endpoint_correction import score as paired
from first_read import score


def _fixture(arm, n=4096):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.default_generator.manual_seed(42)
        net = model.make(arm, "tiny").eval()
        net.copy_head.gate.bias.zero_()
        net.refiner.output.weight.mul_(1.25)
        ids = torch.randint(0, 24, (1, n))
        ids[:, -272:] = ids[:, 64:336]
    return net, ids


@pytest.mark.parametrize(("arm", "width"), [("F1", 16384), ("H1", 4096)])
def test_native_replay(arm, width):
    net, seq = _fixture(arm, width)
    original = seq.clone()
    logits = net.logits

    def observe(h):
        assert h.shape[0] == 64 and torch.is_inference_mode_enabled()
        assert torch.is_autocast_enabled("cpu") and not torch.is_autocast_cache_enabled()
        assert torch.get_autocast_dtype("cpu") == torch.bfloat16
        return logits(h)

    with (
        patch.object(net, "commit", wraps=net.commit) as commit,
        patch.object(net, "logits", side_effect=observe) as raw,
        patch.object(net.refiner.query, "forward", wraps=net.refiner.query.forward) as query,
    ):
        values = score.measure(net, seq, audit=True)
        assert commit.call_count == query.call_count == 2
        assert all(torch.equal(call.args[0], seq[:, :-256]) for call in commit.call_args_list)
        assert raw.call_count == 8 + 4
    assert set(values) == {"one", "one_no_pointer"} and all(type(x) is float for x in values.values())
    assert values["one"] != values["one_no_pointer"]
    assert not net.refiner.query._forward_hooks and torch.equal(seq, original)


@pytest.mark.parametrize("arm", ["F2", "H2"])
def test_frozen_native_mapping_matches_omitted_correction(arm):
    net, seq = _fixture(arm)
    saved = {k: p.clone() for k, p in net.state_dict().items()}
    flags = [(id(p), p.requires_grad, p._version) for p in net.parameters()]
    rng = torch.get_rng_state()
    one = score.as_single(net)
    assert torch.equal(rng, torch.get_rng_state())
    assert one.cfg == model.preset(arm[0] + "1", "tiny")
    for k, p in net.named_parameters():
        q = one.get_parameter(k)
        assert q is not p and q.data_ptr() == p.data_ptr() and not q.requires_grad
    omitted = paired.measure(net, seq)
    assert score.measure(one, seq, audit=True) == {
        "one": omitted["neither"], "one_no_pointer": omitted["neither_no_pointer"]
    }
    assert flags == [(id(p), p.requires_grad, p._version) for p in net.parameters()]
    assert all(torch.equal(v, saved[k]) for k, v in net.state_dict().items())


def test_nonpersistent_buffers_follow_native_registration():
    # Exercise a nonpersistent cache even when the current preset computes rotations inline.
    make = model.make

    def buffered(*args):
        net = make(*args)
        net.refiner.register_buffer("rotary_fixture", torch.zeros(8), persistent=False)
        return net

    with patch.object(model, "make", buffered):
        net, _ = _fixture("H2")
        source = net.refiner.rotary_fixture
        source.copy_(torch.arange(8))
        before = source.clone()
        version = source._version
        one = score.as_single(net)
        assert one.refiner.rotary_fixture.device.type == "cpu"
        assert torch.equal(one.refiner.rotary_fixture, before)
        assert "refiner.rotary_fixture" not in one.state_dict()
        assert net.refiner.rotary_fixture is source and source._version == version
        assert torch.equal(source, before)
    with pytest.raises(ValueError, match="buffer inventory"):
        score.as_single(net)


def test_future_suffix_cannot_change_first_prediction():
    net, ids = _fixture("F1")
    changed = ids.clone()
    changed[:, -256:] = (changed[:, -256:] + 1) % 24
    combine = net.copy_head.combine

    def first(seq):
        seen = []

        def record(raw, h, read, selected):
            mixed = combine(raw, h, read, selected)
            if not seen:
                seen.extend([raw[0].clone(), mixed[0].clone()])
            return mixed

        with patch.object(net.copy_head, "combine", side_effect=record):
            score.measure(net, seq)
        assert len(seen) == 2
        return seen

    assert all(torch.equal(a, b) for a, b in zip(first(ids), first(changed), strict=True))


def test_fail_closed_and_release_query_hook():
    net, x = _fixture("F1")
    with pytest.raises(ValueError):
        score.as_single(net)
    with pytest.raises(ValueError):
        score.measure(_fixture("H2")[0], x)
    for bad in (x[0], x.int(), x[:, :-32], x.expand(2, -1), torch.full_like(x, net.cfg.mask_id)):
        with pytest.raises(ValueError):
            score.measure(net, bad)
    net.refiner.train()
    with pytest.raises(ValueError):
        score.measure(net, x)
    net.eval()
    native = net.score_slots

    def changed(*args, **kwargs):
        raw = native(*args, **kwargs)
        raw[:, -1] = 100
        return raw

    with patch.object(net, "score_slots", side_effect=changed):
        with pytest.raises(ValueError, match="independent CE"):
            score.measure(net, x, audit=True)
    assert not net.refiner.query._forward_hooks

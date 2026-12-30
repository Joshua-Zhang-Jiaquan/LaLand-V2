"""Local writer parity, causality and memory accounting on generated tokens."""

from dataclasses import asdict, dataclass, replace
from unittest.mock import patch

import pytest
import torch
from torch.utils._pytree import tree_map

import architecture
from architecture.network import Model
from iterative.local import LocalMixin, archive_bytes


@dataclass(frozen=True)
class Config(architecture.ModelConfig):
    local_window: int = 256


class Flat(LocalMixin, Model):
    pass


def config(size="tiny"):
    return Config(
        **asdict(
            architecture.preset(
                size,
                copy_dim=64,
                hierarchy=False,
                decoder="ar",
                retrieval="lexical",
                supervision="none",
                refinement="deterministic",
                rounds=2,
            )
        )
    )


def test_disabled_identity_and_parameter_budget():
    c = config()
    torch.manual_seed(121)
    base = Model(c)
    reference = torch.randn(20)
    for window in (0, 256):
        torch.manual_seed(121)
        model = Flat(replace(c, local_window=window))
        torch.testing.assert_close(torch.randn(20), reference, rtol=0, atol=0)
        for k, v in base.state_dict().items():
            assert torch.equal(model.state_dict()[k], v)
        if not window:
            model.load_state_dict(base.state_dict(), strict=True)
    with torch.device("meta"):
        baseline = Model(config("200m")).owners()["L"]
        augmented = Flat(config("200m")).owners()["L"]
    assert baseline < augmented <= 1.02 * baseline
    for invalid in (True, 255, 256.0):
        with pytest.raises(ValueError):
            Flat(replace(c, local_window=invalid))


def test_window_against_full_fp64_attention_and_no_future_or_expired_input():
    torch.manual_seed(55)
    c = config()
    model = Flat(c)
    mixer = model.encoder[0]
    x = torch.randn(2, 11, 32, c.d_model, requires_grad=True)
    rot = model.rotation(x)
    result, _ = mixer(x, rot)
    q, k, v, gate = mixer.qkvg(mixer.norm(x)).double().chunk(4, -1)

    def heads(y, rotate):
        y = y.reshape(2, 11, 32, c.kv_heads, c.dh).transpose(2, 3)
        if rotate:
            y = y / (y.square().mean(-1, keepdim=True) + 1e-6).sqrt()
            left, right = y.chunk(2, -1)
            cos, sin = rot
            y = torch.cat((left * cos - right * sin, right * cos + left * sin), -1)
        return y.transpose(1, 2).flatten(2, 3)

    logits = heads(q, True) @ heads(k, True).transpose(-1, -2) / c.dh**0.5
    pos = torch.arange(352)
    age = pos[:, None] - pos
    prob = logits.masked_fill((age < 0) | (age >= 256), -torch.inf).softmax(-1)
    mixed = (prob @ heads(v, False)).transpose(1, 2).reshape_as(gate)
    reference = x + (mixed * gate.sigmoid()) @ mixer.out.weight.double().T
    torch.testing.assert_close(result.double(), reference, rtol=1e-5, atol=1e-6)
    grad = torch.autograd.grad(result.flatten(1, 2)[:, 300].sum(), x)[0].flatten(1, 2)
    assert not grad[:, :45].any() and not grad[:, 301:].any()
    assert grad[:, 45].abs().sum() > 0


def test_training_replay_and_segment_gradient_parity():
    torch.manual_seed(24)
    model = Flat(config())
    ids = torch.randint(96, (1, 352))
    batch = architecture.corruption(ids, ids.eq(-1), 12, decoder="ar")

    def run(**kwargs):
        model.zero_grad(set_to_none=True)
        loss, *_ = model(ids, *batch, **kwargs)
        loss.sum().backward()
        grads = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
        assert all(torch.isfinite(g).all() for g in grads.values())
        assert grads["encoder.0.qkvg.weight"].abs().sum() > 0
        return loss.detach(), grads

    expected = run(ck=False, policy=(1, 256, 0))
    actual = run(ck=True, segment=128, group=2)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(run(ck=True, segment=128, group=2), actual, rtol=0, atol=0)


@torch.no_grad()
def test_cache_census_and_no_speculative_commit():
    torch.manual_seed(391)
    c = config()
    model = Flat(c).eval()
    ids = torch.randint(96, (1, 384))
    short = model.commit(ids[:, :256])
    state = model.commit(ids[:, 256:], short)
    combined = model.commit(ids)
    torch.testing.assert_close(combined.encoder, state.encoder)
    torch.testing.assert_close(combined.keys.dense(), state.keys.dense())
    torch.testing.assert_close(combined.full, state.full)
    assert archive_bytes(None)["total"] == 0
    for n, carry in ((256, short), (384, state), (384, combined)):
        costs = archive_bytes(carry)
        assert costs["local"] == 255 * 2 * c.kv_heads * c.dh * 4
        assert costs["index"] == 6 * 2**20
        assert costs["archive"] >= n * (2 * c.kv_heads * c.dh + 1) * 4
        assert costs.pop("total") == sum(costs.values())
        alias = carry._replace(full=carry.prior)
        assert archive_bytes(alias)["recurrent"] == costs["recurrent"] - carry.full.nbytes
    assert archive_bytes(short)["archive"] < archive_bytes(state)["archive"]
    before = tree_map(lambda x: x.clone() if torch.is_tensor(x) else x, state)
    with patch.object(model.encoder[0], "forward", side_effect=AssertionError("speculative write")):
        model.predict(state, generate=False, prefix=ids[:, :11])
    torch.testing.assert_close(before, state, rtol=0, atol=0)

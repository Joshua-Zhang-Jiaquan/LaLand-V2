"""CPU references on independent projected tensors and one shared control layer."""

from functools import partial
import math
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import controls
from confirmation_training.binding import bind
from controls import attention as frozen
from controls.network import Layer
from window_groups.attention import banded, exact
from window_groups.geometry import GROUPS


def inputs(n, past=0, *, dtype=torch.float64, heads=4, kv=2, b=2):
    rng = torch.Generator().manual_seed(1457)

    def draw(length, h):
        # Use strided source rows as in the QKV split.
        return torch.randn(b, length, h, 8, generator=rng, dtype=dtype).transpose(1, 2)

    return draw(n, heads), draw(n + past, kv), draw(n + past, kv)


def reference(q, k, v, window):
    length = k.size(2)
    qpos = torch.arange(length - q.size(2), length)
    gap = qpos[:, None] - torch.arange(length)[None, :]
    visible = (gap >= 0) & (gap < window)
    ratio = q.size(1) // k.size(1)
    logits = q @ k.repeat_interleave(ratio, 1).transpose(-1, -2) / math.sqrt(q.size(-1))
    weights = logits.masked_fill(~visible, -torch.inf).softmax(-1)
    return weights @ v.repeat_interleave(ratio, 1)


def derivative(fn, values, seed):
    args = tuple(x.detach().requires_grad_() for x in values)
    out = fn(*args)
    return (out.detach(), *torch.autograd.grad(out, args, seed))


@pytest.mark.parametrize("heads,kv,b,past", [(4, 2, 2, 0), (2, 2, 1, 9), (4, 1, 2, 16)])
def test_explicit_mask_and_derivatives(heads, kv, b, past):
    xs = inputs(139, past, heads=heads, kv=kv, b=b)
    # Non-divisible tail and signs alternating across all group boundaries.
    seed = torch.cos(xs[0]) * torch.arange(139).remainder(2).mul(2).sub(1)[None, None, :, None]
    expected = derivative(partial(reference, window=17), xs, seed)
    for g in GROUPS:
        result = derivative(partial(banded, window=17, tile=4, group=g), xs, seed)
        for actual, target in zip(result, expected, strict=True):
            torch.testing.assert_close(actual, target, atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cross_group_backward(dtype):
    xs = inputs(137, dtype=dtype)
    seed = torch.zeros_like(xs[0])
    # Adjacent queries straddle every 2/4/8/16-tile split. The two sides
    # contribute gradients of opposite signs to shared keys and values.
    seed[:, :, 7::8] = 1
    seed[:, :, 8::8] = -0.75
    expected = derivative(partial(frozen.banded, window=19, tile=4), xs, seed)
    for group in GROUPS:
        result = derivative(partial(banded, window=19, tile=4, group=group), xs, seed)
        for actual, target in zip(result, expected, strict=True):
            assert actual.isfinite().all()
            atol, rtol = (2e-6, 2e-5) if dtype == torch.float32 else (0.004, 0.016)
            torch.testing.assert_close(actual, target, atol=atol, rtol=rtol)


def test_streamed_cache_and_causal_isolation():
    cfg = SimpleNamespace(family="window", window=17, tile=4)
    q, k, v = inputs(139)
    expected = reference(q, k, v, 17)
    for group in GROUPS:
        carry = None
        chunks = []
        start = 0
        for stop in (1, 6, 17, 18, 25, 90, 94, 138, 139):
            segment = (x[:, :, start:stop] for x in (q, k, v))
            out, carry = exact(*segment, carry, cfg, group=group)
            for saved, original in ((carry.keys, k), (carry.values, v)):
                assert torch.equal(saved, original[:, :, max(0, stop - 16) : stop])
                assert saved.untyped_storage().data_ptr() != original.untyped_storage().data_ptr()
            chunks.append(out)
            start = stop
        torch.testing.assert_close(torch.cat(chunks, 2), expected, atol=1e-10, rtol=1e-9)
        altered = [x.clone() for x in (q, k, v)]
        for x in altered:
            x[:, :, 65:] += 3
        actual = banded(*altered, 17, 4, group=group)
        torch.testing.assert_close(actual[:, :, :65], expected[:, :, :65], atol=1e-10, rtol=1e-9)


def test_shared_layer_parameter_gradients_under_replay():
    cfg = controls.preset("tiny", "window", window=17, tile=4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(177)
        layer = Layer(cfg)
        x = torch.randn(2, 105, cfg.d_model, requires_grad=True)
    rot = torch.ones(1, 1, x.size(1), cfg.dh // 2)
    inputs = (x, *layer.parameters())

    def apply(call, z):
        return call(layer, z, (rot, torch.zeros_like(rot)), None, None)[0]

    baseline = apply(Layer.forward, x)
    seed = torch.sin(x.detach())
    grads = torch.autograd.grad(baseline, inputs, seed)
    native = frozen.exact
    for group in GROUPS:
        private = SimpleNamespace(exact=partial(exact, group=group))
        call = bind(Layer.forward, attention=private)
        actual = checkpoint(partial(apply, call), x, use_reentrant=False, preserve_rng_state=False)
        torch.testing.assert_close(actual, baseline, atol=2e-6, rtol=2e-5)
        for got, ref in zip(torch.autograd.grad(actual, inputs, seed), grads, strict=True):
            torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-4)
    assert frozen.exact is native


def test_invalid_requests():
    q, k, v = inputs(11)
    for args in (
        (q, k, v, 5, 2, 32),
        (q, k[:, :, :-1], v[:, :, :-1], 5, 2, 4),
        (q, k, v.float(), 5, 2, 4),
        (q, k, v, 1, 2, 4),
    ):
        with pytest.raises(ValueError):
            banded(*args[:-1], group=args[-1])


def test_dyadic_value_gradients_cross_every_split():
    # With uniform attention, each of the two queries per KV head supplies an
    # exactly representable multiple of 1/16 at every covered position.
    q = torch.zeros(1, 4, 139, 8, dtype=torch.bfloat16)
    k = torch.zeros(1, 2, 139, 8, dtype=torch.bfloat16)
    v = torch.zeros_like(k, requires_grad=True)
    seed = torch.zeros_like(q)
    expected = torch.zeros_like(k)
    for cut in range(16, 139, 8):
        seed[:, :, cut - 1] = 1
        seed[:, :, cut] = -0.5
        expected[:, :, cut - 16 : cut] += 2 / 16
        expected[:, :, cut - 15 : cut + 1] -= 1 / 16
    for g in GROUPS:
        y = banded(q, k, v, 16, 4, group=g)
        assert torch.equal(torch.autograd.grad(y, v, seed)[0], expected)

"""Direct batched VJPs, checkpointed K/V traffic and full-model comparisons."""

from unittest.mock import patch

import pytest
import torch

import architecture
from architecture.archive import Pages
from architecture.network import stream_checkpoint
from long_audit.sparse_cost import compare
from long_audit.sparse_trial import GroupedPages, SparsePages

PROTOTYPES = (SparsePages, GroupedPages)


def replay(cls, dtype, style, prior, ck):
    torch.manual_seed(702)
    b = 2
    # Different widths exercise merge lifetimes and a partial final cut.
    widths = (4, 4, 8, 2, 4, 2, 2, 4, 8, 6, 4, 6, 4, 8)
    leaves = []

    def leaf(n):
        z = torch.randn(b, n, 2, 16, 4, dtype=dtype, requires_grad=True)
        leaves.append(z)
        return z

    k, v = (Pages.append(None, leaf(16)) for _ in range(2)) if prior else (None, None)
    observed = []
    losses = []

    def run(a, b, keys, values, requests):
        a = cls.append(a, keys)
        b = cls.append(b, values)
        return a, b, a.fetch(requests), b.token_read(requests)

    for i, n in enumerate(widths):
        old = 0 if k is None else k.size(1)
        # Invalid negative and out-of-range labels must receive no gradient.
        requests = torch.randint(-2, old + n + 2, (b, n // 2, 3))
        if style == "repeat":
            requests[:, :, 1:] = 0
        if style == "empty":
            requests.fill_(-1)
        if style == "duplicates":
            requests[:, :, 0] = requests[:, :, 1]
        if style == "ragged" and i % 2:
            requests = requests[:, :, :0]
        args = (k, v, leaf(n), leaf(n), requests)
        k, v, keys, values = stream_checkpoint(run, *args) if ck else run(*args)
        observed.extend((keys.detach(), values.detach()))
        for t in (keys, values):
            # A nonlinear term forces checkpoint replay and nonuniform gradients.
            w = torch.randn_like(t)
            losses.append((w * t.tanh()).sum())
    sum(losses).backward()
    return observed, tuple(x.grad for x in leaves)


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("style", ("random", "repeat", "empty", "duplicates", "ragged"))
@pytest.mark.parametrize("prior,ck", ((False, False), (True, False), (True, True)))
def test_batched_archive_and_prior(dtype, style, prior, ck):
    ref = replay(Pages, dtype, style, prior, ck)
    assert all(t is not None and torch.isfinite(t).all() for t in ref[1])
    for cls in PROTOTYPES:
        out = replay(cls, dtype, style, prior, ck)
        torch.testing.assert_close(ref, out, rtol=0, atol=0)


@pytest.mark.parametrize(
    "family",
    ("lexical", "lexical-ar", "indexed-persistent-ar", "latent-persistent", "sparse", "hybrid"),
)
@pytest.mark.parametrize("bf16", (False, True))
@pytest.mark.parametrize("ck", (False, True))
def test_all_parameter_gradients(family, bf16, ck):
    from long_audit.tests.test_long_path import ids, make

    net = make(family)
    x = ids(512).reshape(2, 256)
    answer = torch.zeros_like(x, dtype=torch.bool)
    answer[1, 224:228] = True
    rows = x, *architecture.corruption(x, answer, 203, decoder=net.cfg.decoder)
    opts = {"seeds": [37, 38]}
    if net.cfg.refinement == "diffusion":
        opts["teacher"] = torch.randn(2, 256, 16)
    if net.cfg.supervision == "evidence":
        labels = torch.full((2, 8, 2), -1, dtype=torch.long)
        labels[1, -1, 0] = 0
        opts["evidence"] = labels
    original = Pages.append

    def result(cls):
        calls = []

        def binder(past, t):
            # Restrict the temporary test override to K/V tensors. Routing,
            # labels, token IDs, other recurrent state and inference stay intact.
            if t.ndim == 5 and t.size(-2) == 16 and t.requires_grad:
                calls.append(t.shape)
                return cls.append(past, t)
            return original(past, t)

        net.zero_grad(set_to_none=True)
        with patch.object(Pages, "append", staticmethod(binder if cls != Pages else original)):
            with torch.autocast("cpu", torch.bfloat16, enabled=bf16, cache_enabled=False):
                out = net(*rows, segment=64, group=2, ck=ck, **opts)
                loss = (
                    0.95 * out[0][0] / 256
                    + 0.05 * out[0][1] / 4
                    + 0.05 * out[1].mean()
                    + 0.01 * out[3].mean()
                )
            loss.backward()
        if cls != Pages:
            assert len(calls) >= 8
        grads = {k: p.grad for k, p in net.named_parameters() if p.requires_grad}
        assert all(t is not None and torch.isfinite(t).all() for t in grads.values())
        return tuple(t.detach() for t in out), grads

    ref = result(Pages)
    for cls in PROTOTYPES:
        torch.testing.assert_close(result(cls), ref, atol=0, rtol=0)


@pytest.mark.parametrize("cls", PROTOTYPES)
def test_independent_gradcheck(cls):
    def op(a, b):
        past = cls.append(None, a)
        current = cls.append(past, b)
        return current.fetch(torch.tensor([[[0, 2, 2], [-1, 1, 3]]]))

    args = [
        torch.randn(1, 2, 1, 16, 1, dtype=torch.float64, requires_grad=True) for _ in range(2)
    ]
    assert torch.autograd.gradcheck(op, args, fast_mode=True)


@pytest.mark.parametrize("style", ("random", "repeat", "empty"))
def test_backward_storage_comparison(style):
    report = compare(16, style)
    base = report["Pages"]
    for cls in PROTOTYPES:
        r = report[cls.__name__]
        assert r["cumulative_dense_conversion_bytes"] == 16 * 256 * 2 * 16 * 2
        assert r["peak_bf16_bytes"] < base["peak_bf16_bytes"]
        assert r["cumulative_bf16_bytes"] < base["cumulative_bf16_bytes"]
    assert report["GroupedPages"]["cumulative_add_bf16_bytes"] == 0


def test_reject_evicted_and_bad_addresses():
    data = torch.zeros(1, 4, 1, 16, 2, requires_grad=True)
    past = Pages((data,), 2)
    for cls in PROTOTYPES:
        with pytest.raises(ValueError, match="full prefix"):
            cls.append(past, data)
        with pytest.raises(ValueError, match="int64 IDs"):
            cls.append(None, data).fetch(torch.zeros(1, 2, 3))


@pytest.mark.parametrize("family", ("lexical-persistent", "hybrid"))
def test_outer_group_of_sixteen_with_both_banks(family):
    from long_audit.tests.test_long_path import ids, make

    net = make(family)
    original = Pages.append
    x = ids(576)
    rows = x, *architecture.corruption(x, x.eq(-1), 211, decoder=net.cfg.decoder)

    def run(cls):
        def append(past, t):
            if t.ndim == 5 and t.size(-2) == 16 and t.requires_grad:
                return cls.append(past, t)
            return original(past, t)

        net.zero_grad(set_to_none=True)
        with patch.object(
            Pages, "append", staticmethod(append if cls is not Pages else original)
        ):
            with torch.autocast("cpu", torch.bfloat16, cache_enabled=False):
                result = net(*rows, segment=32, group=16, seeds=[211])
            result[0].sum().backward()
        return result[0].detach(), [p.grad for p in net.parameters() if p.requires_grad]

    ref = run(Pages)
    for cls in PROTOTYPES:
        torch.testing.assert_close(run(cls), ref, rtol=0, atol=0)

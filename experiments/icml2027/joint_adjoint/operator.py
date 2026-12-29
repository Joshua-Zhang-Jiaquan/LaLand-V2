"""Compare native, K/V-only and joint archive reads with the same synthetic adjoints."""

from contextlib import nullcontext
from math import prod

import torch
from torch.utils._pytree import tree_flatten, tree_leaves

from long_audit.sparse_cost import Payload
from .trial import Trial


def same_bits(expected, observed):
    """Exact comparison including every sign bit on mathematical zeros."""
    a, xspec = tree_flatten(expected)
    b, yspec = tree_flatten(observed)
    assert xspec == yspec
    checked = 0
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        if not torch.is_tensor(x):
            assert x == y, (i, x, y)
            continue
        assert x.shape == y.shape and x.dtype == y.dtype
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        left, right = [t.contiguous().reshape(-1).view(torch.uint8) for t in (x, y)]
        if not torch.equal(left, right):
            raise AssertionError(
                (
                    i,
                    x.shape,
                    x.dtype,
                    int((left != right).sum()),
                    float((x.double() - y.double()).abs().max()),
                )
            )
        checked += x.numel()
    return checked


def dimensions(length, segment=4096, h=2, d=64):
    """Per-row logical zero buffers with self-contained even-page cuts and one FP64 log history."""
    if min(length, segment, h, d) <= 0 or length % segment or segment % 32:
        raise ValueError("use equal cuts with 32-token alignment")
    n = length // segment
    streamed = n * (n + 1) // 2 * segment
    kv, history = 4 * h * d, h * (2 * d) * 8 // 16
    return dict(
        positions=length,
        cuts=n,
        kv_prefix_zero=kv * streamed,
        fp64_prefix_zero=history * streamed,
        kv_plus_history_leaf_bytes=length * (kv + history),
    )


class Storage(Payload):
    """Count newly encountered visible tensor storage during backward, including sparse components."""

    def __init__(self, exclude):
        super().__init__(exclude)
        self.fp64 = 0
        self.integer = 0
        self.logical_sparse_output = 0
        self.payload_sparse_output = 0

    def record(self, x, op):
        if x.layout == torch.sparse_coo:
            self.logical_sparse_output += x.numel() * x.element_size()
            self.payload_sparse_output += x._nnz() * (16 + x.element_size() * prod(x.shape[2:]))
        count = len(self.active)
        super().record(x, op)
        if x.layout == torch.strided and len(self.active) > count:
            if x.dtype == torch.float64:
                self.fp64 += x.untyped_storage().nbytes()
            if not x.is_floating_point():
                self.integer += x.untyped_storage().nbytes()


def run(
    policy, style="uniform", cuts=9, dtype=torch.bfloat16, pages=4, dim=8, batch=2, profile=False
):
    if style not in ("uniform", "invalid", "zero", "repeated", "tied", "ragged"):
        raise ValueError("unknown synthetic pattern")
    if pages % 2 or pages < 2 or cuts < 3:
        raise ValueError("need three or more paired-page cuts")
    rng = torch.Generator().manual_seed(9021)
    trial = Trial(policy)
    src, out, upstream, exclude = [], [], [], []
    references = []
    banks = [None, None, None]
    base = 0

    def save(x):
        exclude.append(x)
        return x

    with torch.autograd.graph.saved_tensors_hooks(save, lambda x: x):
        for ci in range(cuts):
            references.append(sum(torch.is_tensor(v) for v in tree_leaves(banks)))
            n = 2 if style == "ragged" and ci + 1 == cuts else pages
            pos = (torch.arange(0, n, 2)[None, :, None] + base).expand(batch, -1, -1)
            pairs = (torch.rand(batch, n // 2, 2, generator=rng) * (pos - 1).clamp_min(1)).long()
            pairs.masked_fill_(pos < 2, -1)
            if style in ("repeated", "zero", "tied"):
                pairs.masked_fill_(pos >= 2, 0)
            ids = torch.cat((pos - 1, pairs), -1)
            if style == "invalid":
                ids[...] = torch.tensor([-1, -12, base + n])
            for j in range(3):
                if style == "tied" and ci % 2:
                    # The same leaf contributes on two distinct cuts.
                    x = src[-3 + j]
                else:
                    shape, kind = ((16, dim), dtype) if j < 2 else ((2 * dim, 1), torch.float64)
                    x = torch.randn(
                        batch, n, 2, *shape, dtype=kind, generator=rng, requires_grad=True
                    )
                    src.append(x)
                banks[j] = trial.append(banks[j], x)
                y = banks[j].fetch(ids if j < 2 else ids[..., 1:])
                out.append(y)
                grad = torch.randn(y.shape, dtype=y.dtype, generator=rng)
                if style == "zero":
                    grad.zero_()
                upstream.append(grad)
            base += n

    probe = Storage(src + out + upstream + exclude) if profile else nullcontext()
    with probe:
        torch.autograd.backward(out, upstream)
    assert all(t.grad is not None for t in src)
    if style in ("invalid", "zero"):
        assert all(not t.grad.count_nonzero() for t in src)
    if style == "invalid":
        assert all(not t.count_nonzero() for t in out)
    stats = dict(refs=sum(references), largest_refs=max(references))
    if profile:
        stats.update(
            observed_bytes=sum(probe.cumulative.values()),
            visible_peak_bytes=probe.peak,
            fp64_bytes=probe.fp64,
            integer_and_bool_bytes=probe.integer,
            sparse_logical_output_bytes=probe.logical_sparse_output,
            sparse_component_output_bytes=probe.payload_sparse_output,
        )
    return ([x.detach() for x in out], [x.grad for x in src]), stats


def compare(**params):
    base, native = run("native", **params)
    result = {"native": native}
    for policy in ("kv", "joint"):
        other, result[policy] = run(policy, **params)
        result["verified_elements"] = same_bits(base, other)
        del other
    return result

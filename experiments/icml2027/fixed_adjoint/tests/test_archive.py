"""Synthetic release-contract tests. No GPU or packet access."""

import pytest
import torch

from architecture.archive import Pages
from architecture.network import stream_checkpoint
from joint_adjoint.operator import same_bits
from long_audit.tests.test_sparse_archive import replay as baseline_replay
from fixed_adjoint.archive import CompactPages, StaticPages, PaddedPages
from fixed_adjoint import probe
from fixed_adjoint.selective import SelectivePages

OPTIONS = (CompactPages, StaticPages, PaddedPages, SelectivePages)


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("style", ("random", "repeat", "duplicates", "empty", "ragged"))
@pytest.mark.parametrize("prior,ck", ((False, False), (True, True)))
def test_ragged_and_prior(dtype, style, prior, ck):
    native = baseline_replay(Pages, dtype, style, prior, ck)
    for cls in OPTIONS:
        same_bits(native, baseline_replay(cls, dtype, style, prior, ck))


@pytest.mark.parametrize("cls", OPTIONS)
def test_gradcheck(cls):
    def visit(a, b, prefix):
        table = cls.append(Pages((prefix,)), a)
        y = table.fetch(torch.tensor([[[0, 0, -1], [1, 2, 3]]]))
        last = cls.append(table, b)
        return y, last.fetch(torch.tensor([[[0, 4, 2], [4, 4, 5], [6, -2, 0]]]))

    inputs = [
        torch.randn(1, 2, 1, 16, 1, requires_grad=True, dtype=torch.float64) for _ in range(3)
    ]
    assert torch.autograd.gradcheck(visit, inputs, fast_mode=True)


def ties(cls, dtype, zero):
    g = torch.Generator().manual_seed(781)
    first = torch.randn(2, 4, 2, 16, 4, dtype=dtype, generator=g, requires_grad=True)
    prefix = torch.randn(2, 2, 2, 16, 4, dtype=dtype, generator=g, requires_grad=True)
    # Noncontiguous views from projections are common in the research model.
    source = torch.randn(2, 9, 4, 16, 2, 4, dtype=dtype, generator=g, requires_grad=True)
    with torch.no_grad():
        first[:, 0] = -0.0
    archive = Pages((prefix,))
    outputs = []
    upstream = []

    def read(archive, x, keys):
        table = cls.append(archive, x)
        return table, table.token_read(keys)

    for step in range(18):
        x = source[:, step // 2].transpose(2, 3) if step % 2 else first
        q = torch.tensor([[[-1, -13, 0], [0, 1, 2], [2, 2, 1], [0, 0, 10**5]]]).repeat(2, 1, 1)
        out_ids = q[:, :, :0] if step == 3 else q
        archive, y = stream_checkpoint(read, archive, x, out_ids)
        outputs.append(y)
        dy = torch.randn(y.shape, dtype=dtype, generator=g)
        if zero:
            dy.zero_()
        upstream.append(dy)
    params = (first, source, prefix)
    grads = torch.autograd.grad(outputs, params, upstream)
    if zero:
        assert all(torch.count_nonzero(t) == 0 for t in grads)
    return outputs, grads


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("zero", (False, True))
def test_shared_writes_crossing_cuts(dtype, zero):
    expected = ties(Pages, dtype, zero)
    for cls in OPTIONS:
        same_bits(expected, ties(cls, dtype, zero))


@pytest.mark.parametrize("cls", OPTIONS)
def test_unread_cut_and_signed_zeros(cls):
    x = torch.full((1, 2, 1, 16, 2), -0.0, dtype=torch.bfloat16, requires_grad=True)
    y = torch.tensor([[[0, 1, 2], [0, -1, 3]]])

    def read(t):
        table = None
        for _ in range(7):
            table = t.append(table, x)
        out = table.fetch(y)
        return out, torch.autograd.grad(out, x, torch.ones_like(out))

    same_bits(read(Pages), read(cls))


def test_compact_leaf_owns_only_its_target_region():
    c, seed = next((c, seed) for c, seed in probe.grid() if c.name == "shared")
    w = probe.Work(c, seed, torch.device("cpu"))
    for name in ("compact", "static", "padded"):
        y, g = w.pair(name)
        assert probe.saved_bytes(g)["logical"] == probe.saved_bytes(g)["physical"]
        del y, g


@pytest.mark.parametrize("arm", ("additive", "lexical", "indexed"))
def test_full_optimizer_resume(arm):
    result = probe.replay(arm)
    assert all(c["checked"] > 0 and c["traced_checked"] > 0 for c in result["checks"].values())


@pytest.mark.parametrize("cuts", [4, 8, 16, 64, 128])
def test_count_and_isolation(cuts):
    table = None
    total = 0
    sparse = 0
    for i in range(cuts):
        data = torch.full((1, 2, 1, 16, 1), float(i), requires_grad=True)
        table = SelectivePages.append(table, data)
        sizes = [x.size(1) for x in table.chunks]
        assert sizes == sorted(sizes, reverse=True)
        assert sizes == sorted(set(sizes), reverse=True)
        assert table.size(1) == 2 * (i + 1)
        total += len(sizes)
        sparse += sum(n >= table.threshold for n in sizes)
    assert total == cuts * (cuts.bit_length() - 1) // 2 + 1
    assert sparse == (cuts * (cuts.bit_length() - 4) // 2 + 1 if cuts >= 8 else 0)
    assert all((x == v).all() for v, x in enumerate(table.chunks[0].split(2, dim=1)))


def test_selective_spans_multiple_large_merges_and_imported_prefix():
    g = torch.Generator().manual_seed(712)
    leaves = [
        torch.randn(2, n, 1, 16, 4, generator=g, dtype=torch.bfloat16, requires_grad=True)
        for n in ([64] + [4] * 32 + [2])
    ]
    keys = []
    upstream = []
    for i, x in enumerate(leaves[1:]):
        keys.append(
            torch.tensor([[[0, 0, 0], [0, 0, 63], [65, 65, 63], [64 + i * 4, -1, 1]]]).repeat(
                2, 1, 1
            )
        )
        upstream.append(torch.randn(2, 4, 3, 1, 16, 4, dtype=torch.bfloat16, generator=g))

    def run(cls):
        table = Pages((leaves[0],))
        y = []
        for x, ids in zip(leaves[1:], keys, strict=True):
            table = cls.append(table, x)
            y.append(table.fetch(ids))
        return y, torch.autograd.grad(y, leaves, upstream)

    same_bits(run(Pages), run(SelectivePages))

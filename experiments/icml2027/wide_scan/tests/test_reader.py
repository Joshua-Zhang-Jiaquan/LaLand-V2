"""Tiny synthetic controls for wider subtraction. No model or corpus I/O."""

import pytest
import torch
from torch.nn import functional as F

from numerics.exclusion import feature
from positive_online import stream
from wide_scan.reader import readout


def inputs(forget=True, write=True):
    gen = torch.Generator().manual_seed(5207)
    k, v = [torch.randn(2, 14, 2, 16, 4, generator=gen) for _ in range(2)]
    f, w = [torch.rand(2, 14, 2, 8, 1, generator=gen) for _ in range(2)]
    data = [k, v, 0.8 + 0.2 * f if forget else None, 0.01 + 0.99 * w if write else None]
    return [None if x is None else x.requires_grad_() for x in data]


def cuts():
    # Missing lanes in either slot, repeated promotions across cuts, distinct rows.
    ids = torch.tensor(
        [
            [[-1, -1], [0, -1], [0, 1], [0, 3], [0, 3], [-1, 0], [-1, -1]],
            [[-1, -1], [-1, -1], [1, 0], [1, 2], [1, 2], [0, 8], [1, 2]],
        ]
    )
    for a, b in ((0, 4), (4, 6), (6, 14)):
        yield a, b, torch.arange(a, b, 2), ids[:, a // 2 : b // 2]


def positive(data):
    """Independent FP64 omission. Every forget applies, including on omitted writes."""
    k, v, f, w = data
    pages = feature(k.double()).transpose(-1, -2) @ F.pad(v.double(), (0, 1), value=1.0)
    chosen = torch.cat([c[-1] for c in cuts()], 1)
    rows = []
    for b, queries in enumerate(chosen.tolist()):
        states = []
        for j, picked in enumerate(queries):
            p = 2 * j
            state = torch.zeros_like(pages[b, 0])
            for i in range(p):
                if f is not None:
                    state = state * f[b, i].double()
                if i != p - 1 and i not in picked:
                    value = pages[b, i]
                    state = state + (value if w is None else value * w[b, i].double())
            states.append(state)
        rows.append(torch.stack(states))
    return torch.stack(rows)


@pytest.mark.parametrize(
    "forget,write", [(False, False), (True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("exact", [False, True])
def test_cross_cut_omission_and_gradients(forget, write, exact):
    data = inputs(forget, write)
    actual = readout(data, cuts(), exact=exact)[0]
    assert actual.dtype == torch.float32
    reference = positive(data)
    grad = torch.randn(actual.shape, generator=torch.Generator().manual_seed(3))
    args = [t for t in data if t is not None]
    got = torch.autograd.grad(actual, args, grad)
    expected = torch.autograd.grad(reference, args, grad.double())
    tol = 2e-6 if exact else 3e-5
    torch.testing.assert_close(actual.double(), reference, rtol=tol, atol=tol)
    for a, b in zip(got, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)
    assert not actual[0, :2].count_nonzero()


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_exact_bank_order_padding_and_gradients(dtype, exact):
    data = [t.detach().to(dtype).requires_grad_() for t in inputs()[:2]]
    got = readout(data, cuts(), exact=exact)
    ref = stream.readout(data, cuts(), 2, native=True)
    for a, b in zip(got[1:], ref[1:], strict=True):
        assert a.dtype == b.dtype and torch.equal(a, b)
    assert not got[1][:, 0].count_nonzero() and not got[2][:, 0].count_nonzero()
    assert not got[3][:, 0].any()

    def lane_grads(row):
        return torch.autograd.grad(row[1].float().sum() + row[2].float().sum(), data)

    for a, b in zip(lane_grads(got), lane_grads(ref), strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("exact", [False, True])
def test_future_cannot_affect_current_boundary(exact):
    data = inputs()
    changed = [x.detach().clone() for x in data]
    for x, value in zip(changed, (5.0, -7.0, 0.8, 1.0), strict=True):
        x[:, 8:] = value
    left, right = (readout(row, cuts(), exact=exact) for row in (data, changed))
    for a, b in zip(left, right, strict=True):
        assert torch.equal(a[:, :5], b[:, :5])
    state = left[0][:, 4]
    decay = torch.autograd.grad(state[..., -1].sum(), data[2], retain_graph=True)[0]
    # Page 3 is promoted in row zero and page 7 is recent. Both still decay the prefix.
    assert (decay[0, [3, 7]] > 0).all()
    grads = torch.autograd.grad(state.square().mean(), data)
    assert all(not g[:, 8:].count_nonzero() for g in grads)
    for i in (0, 1, 3):
        assert grads[i][0, [0, 3, 7]].abs().max() < 3e-5


def test_page_precision_and_independent_promotions():
    # At D=2, zero keys give exactly 1/2 in each feature. A large promoted
    # write hides small updates from a narrow cumulative sum.
    k = torch.zeros(1, 6, 1, 16, 2)
    v = torch.zeros_like(k)
    v[0, 0, 0, :2, 0] = torch.tensor([2**26, 1])
    v[0, 2, 0, 0, 0] = -(2**26)
    v[0, 0, 0, 0, 1] = 1
    v[0, 1, 0, 0, 1] = 2**30
    ids = torch.tensor([[[-1, -1], [0, -1], [1, -1]]])
    parts = [(0, 6, torch.arange(0, 6, 2), ids)]
    for exact in (False, True):
        state = readout([k, v], parts, exact=exact)[0][0, 2, 0]
        want = torch.tensor([0.5 if exact else 0.0, 0.5, 16.0])
        assert torch.equal(state, want.expand_as(state))
    # A single fused FP32 contraction over the two promotions would lose page 2.
    ids[0, 2] = torch.tensor([0, 2])
    v.zero_()
    v[0, :3, 0, 0, 0] = torch.tensor([2**26, 2, 1])
    state = readout([k, v], parts)[0][0, 2, 0]
    assert (state[:, 0] == 1).all()


@pytest.mark.parametrize("exact", [False, True])
def test_surviving_coefficient_stays_wide(exact):
    # A rounded coefficient on the promoted page would dominate the small background.
    k = torch.zeros(1, 6, 1, 16, 2)
    v = torch.zeros_like(k)
    v[0, 0, 0, 0, 0] = 2**28
    v[0, 2, 0, 0, 0] = 2
    f = torch.full((1, 6, 1, 4, 1), 0.8)
    w = torch.full_like(f, 0.37)
    cuts = [
        (0, 2, torch.tensor([0]), torch.tensor([[[-1, -1]]])),
        (2, 6, torch.tensor([2, 4]), torch.tensor([[[0, -1], [0, 1]]])),
    ]
    state = readout([k, v, f, w], cuts, exact=exact)[0][0, 2, 0, :, 0]
    expected = w[0, 2, 0, :, 0] * f[0, 3, 0, :, 0]
    torch.testing.assert_close(state, expected, rtol=0, atol=2e-7)


@pytest.mark.parametrize(
    "invalid",
    [
        lambda p: p[:-1],
        lambda p: p[1:],
        lambda p: [p[0], *p],
        lambda p: [(0, 3, *p[0][2:]), *p[1:]],
        lambda p: [(0, 4, torch.tensor([0, 3]), p[0][3]), *p[1:]],
        lambda p: [(0, 4, p[0][2], p[0][3][:, :, :1]), *p[1:]],
        lambda p: [(0, 4, p[0][2], p[0][3].float()), *p[1:]],
    ],
)
def test_invalid_cuts(invalid):
    with pytest.raises(ValueError):
        readout(inputs(), invalid(list(cuts())))


@pytest.mark.parametrize("pair", [[-2, -1], [0, 0], [7, -1], [8, -1], [13, 2]])
def test_invalid_ids(pair):
    parts = list(cuts())
    parts[-1][3][0, 1] = torch.tensor(pair)
    with pytest.raises(ValueError):
        readout(inputs(), parts)


def test_reject_bad_inputs_and_accept_gate_boundaries():
    k, v, f, w = [x.detach() for x in inputs()]
    for data in (
        [k],
        [k, v, f],
        [k, v.double()],
        [k, torch.empty_like(v, device="meta")],
        [k, v[:, :-1]],
        [k, v * float("nan")],
        [k, v, f[..., :1, :], w],
        [k, v, f, w.double()],
        [k, v, f * 0 + 0.799, w],
        [k, v, f, w * 0],
        [k, v, f, w * 0 + 1.1],
        [k, v, f * 0 + 1.1, None],
    ):
        with pytest.raises(ValueError):
            readout(data, cuts())
    with pytest.raises(ValueError):
        readout([k, v], cuts(), exact=1)
    readout([k, v, f * 0 + 0.8, w * 0 + 1e-6], cuts())
    readout([k, v, f * 0 + 1, w * 0 + 1], cuts())

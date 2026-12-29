"""CPU FP32 exclusion by positive dyadic composition, with a tiled first-order adjoint."""

from typing import NamedTuple

import torch
from torch.autograd.function import once_differentiable

from .plan import layout, make_plan


class Result(NamedTuple):
    state: torch.Tensor
    ids: torch.Tensor
    tokens: torch.Tensor


def _level(tree, shape, depth):
    start = shape.offsets[depth]
    n = shape.pages >> depth
    return tree.narrow(0, start, shape.batch * n).view(shape.batch, n, *tree.shape[1:])


def _siblings(tree, shape, depth):
    """Return disjoint complete left, right and parent views."""
    children = _level(tree, shape, depth - 1)
    parent = _level(tree, shape, depth)
    end = parent.size(1) * 2
    return children[:, :end:2], children[:, 1:end:2], parent


def _build(per, forget, write, shape):
    # Only fresh storage is mutated. No arithmetic ever writes a child.
    w = per.new_empty((shape.nodes, *per.shape[2:]))
    w[0].zero_()
    f = None
    if forget is not None:
        f = forget.new_empty((shape.nodes, *forget.shape[2:]))
        f[0].fill_(1.0)
    if not shape.pages:
        return w, f
    leaves = _level(w, shape, 0)
    if write is None:
        leaves.copy_(per)
    else:
        torch.mul(per, write, out=leaves)
    if f is not None:
        _level(f, shape, 0).copy_(forget)
    for depth in range(1, len(shape.offsets)):
        left, right, parent = _siblings(w, shape, depth)
        if f is None:
            torch.add(left, right, out=parent)
        else:
            a, b, c = _siblings(f, shape, depth)
            torch.mul(a, b, out=c)
            torch.addcmul(right, left, b, out=parent)
    return w, f


def _replay(w, f, edges, out, save=False):
    prior = []
    out.zero_()
    for writes, factors in edges:
        if f is not None:
            if save:
                prior.append(out.clone())
            out.mul_(f.index_select(0, factors))
        out.add_(w.index_select(0, writes))
    return prior


def _reduce(shape, dw, df, w, f):
    # An internal node receives direct query gradients AND every ancestor's
    # contribution. Descend once after all repeated queries have accumulated.
    for depth in reversed(range(1, len(shape.offsets))):
        dl, dr, g = _siblings(dw, shape, depth)
        dr.add_(g)
        if df is None:
            dl.add_(g)
        else:
            a, b, _ = _siblings(f, shape, depth)
            da, db, h = _siblings(df, shape, depth)
            left, _, _ = _siblings(w, shape, depth)
            dl.addcmul_(g, b)
            da.addcmul_(h, b)
            db.addcmul_(h, a)
            db.add_((g * left).sum(-1, keepdim=True))


class _Positive(torch.autograd.Function):
    """Avoid a full table-sized gather adjoint at each tile or prefix query."""

    @staticmethod
    def forward(ctx, per, forget, write, plan):
        shape = plan.shape
        w, f = _build(per, forget, write, shape)
        y = per.new_empty((shape.batch * plan.queries, *per.shape[2:]))
        offset = 0
        for edges in plan.tiles:
            n = edges.size(-1)
            _replay(w, f, edges, y[offset : offset + n])
            offset += n
        ctx.plan = plan
        # Additive and write-only query derivatives need no matrix history.
        ctx.save_for_backward(
            w if f is not None else None, f, per if write is not None else None, write
        )
        return y.view(shape.batch, plan.queries, *per.shape[2:])

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        w, f, per, write = ctx.saved_tensors
        plan = ctx.plan
        shape = plan.shape
        dy = upstream.reshape(shape.batch * plan.queries, *upstream.shape[2:])
        dw = dy.new_zeros((shape.nodes, *dy.shape[1:]))
        df = None if f is None else torch.zeros_like(f)
        offset = 0
        for edges in plan.tiles:
            n = edges.size(-1)
            g = dy[offset : offset + n]
            if f is not None:
                previous = _replay(w, f, edges, torch.empty_like(g), save=True)
                g = g.clone()
            for j in reversed(range(len(edges))):
                writes, factors = edges[j]
                dw.index_add_(0, writes, g)
                if f is not None:
                    before = previous.pop()
                    df.index_add_(0, factors, (g * before).sum(-1, keepdim=True))
                    g.mul_(f.index_select(0, factors))
            offset += n
        _reduce(shape, dw, df, w, f)
        # The sentinel is a constant, regardless of how often it was referenced.
        # Return compact leaves so upstream never retains the internal levels.
        dw = dw[1 : 1 + shape.batch * shape.pages].view(shape.batch, shape.pages, *dy.shape[1:])
        df = (
            None
            if df is None
            else df[1 : 1 + shape.batch * shape.pages]
            .view(shape.batch, shape.pages, *df.shape[1:])
            .clone()
        )
        if write is None:
            return dw.clone(), df, None, None
        dwrite = (dw * per).sum(-1, keepdim=True)
        return dw * write, df, dwrite, None


def scan(
    per, positions, chosen=None, *, forget=None, write=None, recent=True, one_based=False, tile=8
):
    """One clean page table, one grouped read at all requested prefix lengths.

    per is [B,P,H,F,D+1] FP32, with the nonnegative mass in the last column.
    Optional diagonal multipliers are [B,P,H,F,1]. Default IDs are zero-based
    with -1 padding. one_based=True instead allows zero padding and IDs 1..P.
    Returned IDs always use the original zero-based convention and -1 padding.
    """
    if (
        per.device.type != "cpu"
        or per.dtype != torch.float32
        or per.ndim != 5
        or min(per.shape[2:]) < 1
        or not bool(torch.isfinite(per.detach()).all())
        or bool((per[..., -1] < 0).any())
    ):
        raise ValueError("expected finite CPU FP32 page matrices with nonnegative mass")
    for factor in (forget, write):
        if factor is not None and (
            factor.dtype != per.dtype
            or factor.device != per.device
            or factor.shape != (*per.shape[:-1], 1)
            or not bool(((factor >= 0) & (factor <= 1)).all())
        ):
            raise ValueError("expected finite diagonal probabilities")
    plan, ids, count = make_plan(
        layout(*per.shape[:2]),
        positions,
        chosen,
        recent=recent,
        one_based=one_based,
        gated=forget is not None,
        tile=tile,
    )
    state = _Positive.apply(per, forget, write, plan)
    return Result(state, ids, count)

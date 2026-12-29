"""Isolated first-order K/V archive prototypes. No trainer imports or registration.

Only eager CPU has been checked. These prototypes implement the differentiable
full-history bank. Eviction, offloaded archives and second derivatives are outside
the experimental path. Selection and the original dense forward are unchanged.
"""

from typing import NamedTuple

import torch
from torch.autograd.function import once_differentiable

from architecture.archive import Pages


def _coo(index, values, shape):
    # Every caller constructs lexicographically sorted, distinct (batch, page)
    # keys. All head, page-token and value dimensions form one dense payload.
    return torch.sparse_coo_tensor(index, values, size=shape, is_coalesced=True)


class _Write(torch.autograd.Function):
    """The preceding projection expects a conventional gradient for this cut."""

    @staticmethod
    def forward(ctx, chunk):
        return chunk

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return grad.to_dense() if grad.layout == torch.sparse_coo else grad


class _Merge(torch.autograd.Function):
    """Concatenate normally and split only the pages present in the adjoint."""

    @staticmethod
    def forward(ctx, left, right):
        ctx.left = left.size(1)
        return torch.cat((left, right), 1)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        cut = ctx.left
        if grad.layout == torch.strided:
            return grad[:, :cut], grad[:, cut:]
        b, n, *shape = grad.shape
        grad = grad.coalesce()
        idx = grad.indices()
        values = grad.values()
        side = idx[1] < cut
        left = _coo(idx[:, side], values[side], (b, cut, *shape))
        other = idx[:, ~side].clone()
        other[1] -= cut
        right = _coo(other, values[~side], (b, n - cut, *shape))
        return left, right


class _Fetch(torch.autograd.Function):
    """Preserve the original repeated-index reduction order within a read."""

    @staticmethod
    def forward(ctx, ids, *chunks):
        ctx.save_for_backward(ids)
        ctx.widths = tuple(x.size(1) for x in chunks)
        return Pages(chunks).fetch(ids)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (ids,) = ctx.saved_tensors
        batch = ids.size(0)
        shape = grad.shape[3:]
        row = torch.arange(batch, device=ids.device)[:, None, None].expand_as(ids)
        start = 0
        result = [None]
        for width in ctx.widths:
            valid = (ids >= start) & (ids < start + width)
            keys = row[valid] * width + ids[valid] - start
            distinct, inverse = torch.unique(keys, sorted=True, return_inverse=True)
            idx = torch.stack((distinct // width, distinct % width))
            values = grad.new_zeros((distinct.numel(), *shape))
            # Scatter into newly allocated storage. Never mutate an incoming
            # gradient or a tensor that will be needed by checkpoint replay.
            values.index_put_((inverse,), grad[valid], accumulate=True)
            result.append(_coo(idx, values, (batch, width, *shape)))
            start += width
        return tuple(result)


def _check(past, x):
    if x.ndim != 5 or x.size(1) == 0 or x.size(3) != 16 or not x.is_floating_point():
        raise ValueError("expected a nonempty floating K/V chunk [batch,pages,heads,16,dim]")
    if past is not None and (past.start or past.chunks[0].device != x.device):
        raise ValueError("the experiment requires a full prefix on one device")


def _fetch(ids, chunks):
    if (
        ids.ndim != 3
        or ids.size(0) != chunks[0].size(0)
        or ids.device != chunks[0].device
        or ids.dtype != torch.long
    ):
        raise ValueError("expected local int64 IDs [batch,blocks,slots]")
    return _Fetch.apply(ids, *chunks)


class SparsePages(NamedTuple):
    """Baseline sparse alternative. PyTorch adds each visitor's sparse gradient."""

    chunks: tuple
    start: int = 0

    size = Pages.size
    token_read = Pages.token_read

    @staticmethod
    def append(past, x):
        _check(past, x)
        chunks = [] if past is None else list(past.chunks)
        if isinstance(past, Pages):
            chunks = [_Write.apply(c) for c in chunks]
        x = _Write.apply(x)
        while chunks and chunks[-1].size(1).bit_length() <= x.size(1).bit_length():
            x = _Merge.apply(chunks.pop(), x)
        return SparsePages(tuple(chunks) + (x,))

    def fetch(self, ids):
        return _fetch(ids, self.chunks)


class _ReadAliases(torch.autograd.Function):
    """Collect one adjoint per read and the eventual merge in a single node."""

    @staticmethod
    def forward(ctx, x, uses):
        # The same storage backs all outputs. Allocating gradients for unvisited
        # outputs would defeat the purpose of a compact accumulator.
        ctx.set_materialize_grads(False)
        return (x,) * (uses + 1)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        # Accumulate the gradient from the later merge first, then each read
        # in reverse chronological order. This order matters in BF16.
        valid = [g for g in reversed(grads) if g is not None]
        if len(valid) < 2:
            return (valid[0] if valid else None), None
        if any(g.layout != torch.sparse_coo for g in valid):
            raise ValueError("read K/V through fetch() or token_read() only")
        valid = [g.coalesce() for g in valid]
        first = valid[0]
        _, width, *shape = first.shape
        keys = torch.cat([g.indices()[0] * width + g.indices()[1] for g in valid])
        unique, inverse = torch.unique(keys, sorted=True, return_inverse=True)
        index = torch.stack((unique // width, unique % width))
        values = first.values().new_zeros((unique.numel(), *shape))
        pos = 0
        for g in valid:
            stop = pos + g._nnz()
            values.index_put_((inverse[pos:stop],), g.values(), accumulate=True)
            pos = stop
        return _coo(index, values, first.shape), None


class GroupedPages(NamedTuple):
    """Immutable fan-out for the binary archive. Each append consumes a read slot.

    One use per cut is enough for the supplied shared bank and per-layer
    controls. Multiple fetches on the same cut share that cut's slot.
    """

    groups: tuple
    ages: tuple
    start: int = 0
    size = Pages.size
    token_read = Pages.token_read

    @property
    def chunks(self):
        return tuple(g[0] for g in self.groups)

    @staticmethod
    def append(past, x):
        _check(past, x)
        if isinstance(past, Pages):
            groups = [(_Write.apply(c),) for c in past.chunks]
            ages = [1] * len(groups)
        else:
            groups = [] if past is None else [a[1:] for a in past.groups]
            ages = [] if past is None else list(past.ages)
        x = _Write.apply(x)
        life = 1
        # For equal cuts a chunk covering L cuts survives exactly L reads.
        # Reserve one additional output for its eventual merge.
        while groups and groups[-1][-1].size(1).bit_length() <= x.size(1).bit_length():
            x = _Merge.apply(groups.pop()[-1], x)
            life += ages.pop()
        for i, group in enumerate(groups):
            if len(group) == 1:
                # An imported prefix or uneven final cuts can extend a lifetime.
                groups[i] = _ReadAliases.apply(group[-1], ages[i])
        return GroupedPages(tuple(groups) + (_ReadAliases.apply(x, life),), tuple(ages) + (life,))

    def fetch(self, ids):
        return _fetch(ids, self.chunks)

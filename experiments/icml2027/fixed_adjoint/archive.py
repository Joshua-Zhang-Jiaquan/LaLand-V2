"""Fixed-size, first-order adjoints for one shared K or V archive.

The primal archive is a binary stack of immutable chunks. During backward
a visit has a fixed number of slots. A chunk materializes a dense adjoint
once at the end of its lifetime. No caller-owned storage is modified.
"""

from typing import NamedTuple

import torch
from torch.autograd.function import once_differentiable

from architecture.archive import Pages


class _Slots(torch.autograd.Function):
    """Merge only on growth, fan out views and reserve a dense edge for the next merge."""

    @staticmethod
    def forward(ctx, uses, pad, *pieces):
        ctx.widths = tuple(x.size(1) for x in pieces)
        ctx.pad = pad
        ctx.set_materialize_grads(False)
        if pad:
            sample = pieces[-1]
            pieces += (sample.new_full((sample.size(0), 1, *sample.shape[2:]), -0.0),)
        x = torch.cat(pieces, 1) if len(pieces) > 1 else pieces[0]
        return tuple(x.view_as(x) for _ in range(uses)) + (x[:, :-1] if pad else x.view_as(x),)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        later = grads[-1]
        result = None
        for g in reversed(grads[:-1]):
            if g is None:
                continue
            if g.layout != torch.sparse_coo:
                raise RuntimeError("read through the archive, never an alias directly")
            if result is None:
                # A subsequent merge may pass a view into another gradient. Own all writes.
                if later is None:
                    result = g._values().new_zeros(g.shape)
                elif ctx.pad:
                    result = g._values().new_empty(g.shape)
                    result[:, :-1].copy_(later)
                    result[:, -1].zero_()
                else:
                    result = later.clone(memory_format=torch.contiguous_format)
            b, k = g._indices().unbind()
            result.flatten(0, 1).index_add_(0, b * result.size(1) + k, g._values())
        output = later if result is None else result[:, :-1] if ctx.pad else result
        if output is None:
            return None, None, *([None] * len(ctx.widths))
        grad = list(output.split(ctx.widths, 1))
        # A leaf can otherwise retain an entire historical chunk behind its small gradient view.
        grad[-1] = compact(grad[-1])
        return None, None, *grad


def read_slots(ids, grad):
    """Reduce duplicate page destinations once per visit with no variable-size output.

    sort and cummax assign each query the first slot in its sorted equal-ID run.
    Keep one contribution at each such slot. The scatter sees incoming derivatives
    in their original order, which matters for BF16.
    """
    b, q, k = ids.shape
    n = q * k
    if n == 0:
        return ids.reshape(b, 0), grad.flatten(1, 2)
    sorted_ids, order = ids.reshape(b, n).sort(dim=1)
    begin = torch.ones_like(sorted_ids, dtype=torch.bool)
    begin[:, 1:] = sorted_ids[:, 1:] != sorted_ids[:, :-1]
    slot = torch.arange(n, device=ids.device).expand(b, -1)
    starts = slot.masked_fill(~begin, 0).cummax(1).values
    inverse = torch.empty_like(order).scatter_(1, order, starts)
    values = grad.new_zeros((b, n, *grad.shape[3:]))
    row = torch.arange(b, device=ids.device)[:, None]
    values.index_put_((row, inverse), grad.flatten(1, 2), accumulate=True)
    return sorted_ids.masked_fill(~begin, -1), values


class _Visit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids, pad, *chunks):
        ctx.save_for_backward(ids)
        ctx.widths = tuple(c.size(1) - int(pad) for c in chunks)
        ctx.pad = pad
        if not pad:
            return Pages(chunks).fetch(ids)
        # One real contribution and a constant -0 in every other chunk. Adding
        # -0 preserves the sign of a supplied +/-0 page. Invalid reads are +0.
        value, offset = None, 0
        batches = torch.arange(ids.size(0), device=ids.device)[:, None, None]
        for x, w in zip(chunks, ctx.widths, strict=True):
            local = torch.where((ids >= offset) & (ids < offset + w), ids - offset, w)
            flat = (batches * x.size(1) + local).reshape(-1)
            cur = x.flatten(0, 1).index_select(0, flat).reshape(*ids.shape, *x.shape[2:])
            value = cur if value is None else value + cur
            offset += w
        return value.masked_fill(((ids < 0) | (ids >= offset))[..., None, None, None], 0.0)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (ids,) = ctx.saved_tensors
        b = ids.size(0)
        keys, payload = read_slots(ids, grad)
        rows = torch.arange(b, device=ids.device)[:, None].expand_as(keys)
        parts = [None, None]
        offset = 0
        flat = payload.flatten(0, 1)
        total = sum(ctx.widths)
        if ctx.pad:
            # Invalid queries were filled with literal zeros in forward.
            flat = payload.masked_fill(
                ((keys < 0) | (keys >= total))[..., None, None, None], 0.0
            ).flatten(0, 1)
        for width in ctx.widths:
            ok = (keys >= offset) & (keys < offset + width)
            index = torch.where(ok, keys - offset, width if ctx.pad else 0)
            values = (
                flat
                if ctx.pad
                else payload.masked_fill(~ok[..., None, None, None], 0.0).flatten(0, 1)
            )
            indices = torch.stack((rows, index)).flatten(1, 2)
            # Empty and repeated slots are allowed. These are uncoalesced
            # temporary tensors, consumed only by the matching _Slots node.
            parts.append(
                torch.sparse_coo_tensor(
                    indices,
                    values,
                    size=(b, width + int(ctx.pad), *grad.shape[3:]),
                    is_coalesced=False,
                )
            )
            offset += width
        return tuple(parts)


def _append(cls, pad, past, x):
    if (
        x.ndim != 5
        or x.size(1) == 0
        or x.size(3) != 16
        or not x.is_floating_point()
        or x.device.type != "cpu"
    ):
        raise ValueError("expected CPU floating page views")
    if past is not None and (past.start or type(past) not in (Pages, cls)):
        raise ValueError("need a complete native or matching training prefix")
    if past is None:
        groups, ages = [], []
    elif isinstance(past, Pages):
        groups = [(_Own.apply(c),) for c in past.chunks]
        ages = [1] * len(groups)
    else:
        groups = [g[1:] for g in past.groups]
        ages = list(past.ages)
    width, life = x.size(1), 1
    pieces = [x]
    while groups:
        older = groups[-1][-1]
        n = older.size(1)
        if n.bit_length() > width.bit_length():
            break
        groups.pop()
        pieces.append(older)
        width += n
        life += ages.pop()
    # Consume the final dense edge of an older chunk. A short last cut or
    # imported prefix can extend the lifetime across a second alias group.
    for i, g in enumerate(groups):
        if len(g) == 1:
            groups[i] = _Slots.apply(ages[i], pad, g[-1])
    return cls(tuple(groups) + (_Slots.apply(life, pad, *reversed(pieces)),), tuple(ages) + (life,))


def _fetch(self, ids, pad):
    if (
        ids.ndim != 3
        or ids.size(0) != self.size(0)
        or ids.dtype != torch.long
        or ids.device.type != "cpu"
    ):
        raise ValueError("need local int64 [batch,queries,slots] visits")
    return _Visit.apply(ids, pad, *(g[0] for g in self.groups))


class StaticPages(NamedTuple):
    groups: tuple
    ages: tuple
    start: int = 0
    size = Pages.size
    token_read = Pages.token_read

    @staticmethod
    def append(past, x):
        return _append(StaticPages, False, past, x)

    @property
    def chunks(self):
        return tuple(g[0] for g in self.groups)

    def fetch(self, ids):
        return _fetch(self, ids, False)


class PaddedPages(NamedTuple):
    groups: tuple
    ages: tuple
    start: int = 0
    size = Pages.size
    token_read = Pages.token_read

    @staticmethod
    def append(past, x):
        return _append(PaddedPages, True, past, x)

    @property
    def chunks(self):
        return tuple(g[0][:, :-1] for g in self.groups)

    def fetch(self, ids):
        return _fetch(self, ids, True)


def compact(grad):
    if grad.untyped_storage().nbytes() > grad.numel() * grad.element_size():
        return grad.clone(memory_format=torch.contiguous_format)
    return grad


class _Own(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        return compact(g)


class CompactPages(NamedTuple):
    """Native gather, native addition and one local copy on a narrow gradient view."""

    chunks: tuple
    start: int = 0
    size = Pages.size
    token_read = Pages.token_read
    fetch = Pages.fetch

    @staticmethod
    def append(past, x):
        if (
            x.device.type != "cpu"
            or past is not None
            and (past.start or type(past) not in (Pages, CompactPages))
        ):
            raise ValueError("expected a complete CPU training prefix")
        if isinstance(past, Pages):
            past = Pages(tuple(_Own.apply(v) for v in past.chunks))
        return CompactPages(*Pages.append(past, _Own.apply(x)))

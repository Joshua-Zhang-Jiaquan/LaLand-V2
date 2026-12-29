"""Chunk contractions and rematerialization. The graph saves only views and summaries."""

from typing import NamedTuple

import torch
from torch.autograd.function import once_differentiable

import model


class Spec(NamedTuple):
    batch: int
    heads: int
    width: int
    dtype: torch.dtype
    forget: bool
    write: bool

    @property
    def columns(self):
        return 2 + int(self.forget) + int(self.write)


class Transition(NamedTuple):
    state: torch.Tensor
    decay: torch.Tensor | None


class Step(NamedTuple):
    pieces: int  # zero denotes an already-complete summary
    skip: tuple


def compose(left, right):
    """Apply left before right, including decay of all earlier contributions."""
    if left is None:
        return right
    if right.decay is None:
        return Transition(left.state + right.state, None)
    return Transition(torch.addcmul(right.state, left.state, right.decay), right.decay * left.decay)


def _local(spec, skip, arrays):
    """One exact positive contraction over retained raw tokens in this chunk."""
    k, v = arrays[:2]
    n = k.size(1)
    f = arrays[2] if spec.forget else None
    w = arrays[-1] if spec.write else None
    total = None
    if f is not None:
        inclusive = f.flip(1).cumprod(1).flip(1)
        # Avoid a retained view into all C products per completed leaf.
        total = inclusive[:, 0].clone()
        survival = torch.cat((inclusive[:, 1:], torch.ones_like(f[:, :1])), 1)
        w = survival if w is None else w * survival
    if skip:
        if len(skip) == n:
            return Transition(
                k.new_zeros(
                    (k.size(0), spec.heads, 2 * spec.width, spec.width + 1), dtype=torch.float32
                ),
                total,
            )
        keep = torch.tensor([i for i in range(n) if i not in skip], dtype=torch.long)
        k, v = k.index_select(1, keep), v.index_select(1, keep)
        if w is not None:
            w = w.index_select(1, keep)
    # Fold page weights into key features. Avoid per-page feature/value matrices.
    features = model.phi(k)
    if w is not None:
        features = features * w.transpose(-1, -2)
    features = features.transpose(1, 2).flatten(2, 3)
    value = model.append_one(v).transpose(1, 2).flatten(2, 3)
    return Transition(features.transpose(-1, -2) @ value, total)


def _execute(spec, batch, steps, tensors):
    out = None
    start = 0
    with torch.autocast("cpu", enabled=False):
        for pieces, skip in steps:
            if not pieces:
                node = Transition(tensors[start], tensors[start + 1] if spec.forget else None)
                start += 1 + int(spec.forget)
            else:
                end = start + pieces * spec.columns
                fields = tensors[start:end]
                if pieces > 1:
                    fields = tuple(
                        torch.cat(fields[i :: spec.columns], 1) for i in range(spec.columns)
                    )
                node = _local(spec, skip, fields)
                start = end
            out = compose(out, node)
        if start != len(tensors):
            raise ValueError("invalid chunk execution plan")
        if out is None:
            shape = (batch, spec.heads, 2 * spec.width)
            out = Transition(
                torch.zeros((*shape, spec.width + 1), dtype=torch.float32),
                torch.ones((*shape, 1), dtype=torch.float32) if spec.forget else None,
            )
        return out


class _Fold(torch.autograd.Function):
    """Replay a completed leaf or one causal query, never the full archive."""

    @staticmethod
    def forward(ctx, spec, batch, steps, anchor, *inputs):
        ctx.recipe = (spec, batch, steps)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*inputs)
        return tuple(_execute(spec, batch, steps, inputs))

    @staticmethod
    @once_differentiable
    def backward(ctx, g, h):
        # The empty split supplies mathematically zero gradients for cuts
        # never read, without inspecting any future K/V or gate value.
        zero = torch.zeros((), dtype=torch.float32) if ctx.needs_input_grad[3] else None
        args = [x.detach().requires_grad_(x.requires_grad) for x in ctx.saved_tensors]
        active = [i for i, x in enumerate(args) if x.requires_grad]
        dst = [None] * len(args)
        if active:
            with torch.enable_grad(), torch.autocast("cpu", enabled=False):
                y, f = _execute(*ctx.recipe, args)
                loss = None
                if g is not None and y.requires_grad:
                    loss = (y * g).sum()
                if h is not None and f is not None and f.requires_grad:
                    term = (h * f).sum()
                    loss = term if loss is None else loss + term
                if loss is not None:
                    values = torch.autograd.grad(loss, [args[i] for i in active], allow_unused=True)
                    for i, dx in zip(active, values, strict=True):
                        dst[i] = dx
        return None, None, None, zero, *dst


def fold(spec, batch, steps, anchor, inputs):
    return Transition(*_Fold.apply(spec, batch, tuple(steps), anchor, *inputs))

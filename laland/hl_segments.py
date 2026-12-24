"""Exact reverse replay for long documents. No parameter updates happen here."""

import math

import torch
import torch.nn.functional as F

from .hl_checkpoint import gather
from .hl_config import REPLAY_GROUP, SEGMENT


def align(args, segment=SEGMENT):
    """Match collective counts even when another rank supplies a dummy document."""
    ids, valid, *context = args
    width = max(gather(ids.size(1)))
    if width > segment and width > ids.size(1):
        pad = (0, width - ids.size(1))
        return F.pad(ids, pad), F.pad(valid, pad, value=False), *context
    return args


def precision(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


@torch.no_grad()
def advance(model, args, state, start, segment):
    ids, valid, *context = args
    sl = slice(start, start + segment)
    with precision(ids.device):
        return model(ids[:, sl], valid[:, sl], *context, state=state, advance=True)


def reverse(model, args, clean, factor, state, carry, start, span):
    ids, valid, *context = args
    sl = slice(start, start + span + 1)
    incoming = state.boundary(ids.device, gradients=True) if state is not None else None
    with precision(ids.device):
        ce, aux, norm, hits, outputs = model(
            ids[:, sl],
            valid[:, sl],
            *context,
            None if clean is None else clean[:, sl],
            state=incoming,
            span=span,
        )
        loss = (ce.sum() + 0.1 * aux) * factor
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite H/L objective")
    # Each local loss is scaled once. Downstream sensitivities already include factor.
    values, grads = [loss], [torch.ones_like(loss)]
    if carry is not None:
        for value, grad in zip(outputs, carry, strict=True):
            if grad is not None and value.requires_grad:
                values.append(value)
                grads.append(grad)
    torch.autograd.backward(values, grads)
    prior = tuple(t.grad for t in incoming.tensors()) if incoming is not None else None
    return ce.detach(), aux.detach(), norm, hits, prior


def segment_gradients(model, args, clean, factor, stride, *, segment=SEGMENT, group=REPLAY_GROUP):
    """Replay groups in reverse and differentiate through every state boundary.

    Keep only group starts on the host. Rebuild at most one group of device states
    at a time, then retain the activation graph of just one segment at a time.
    """
    if segment < 1 or segment % stride or group < 1:
        raise ValueError("Replay needs positive, stride-aligned segments and groups")
    ids = args[0]
    starts = range(0, ids.size(1), segment)
    checkpoints = [None]
    state = None
    for i in range(((len(starts) - 1) // group) * group):
        state = advance(model, args, state, starts[i], segment)
        if (i + 1) % group == 0:
            checkpoints.append(state.boundary("cpu"))
    del state
    carry = None
    ce = aux = squares = hits = anchors = 0
    for g in reversed(range(len(checkpoints))):
        first = g * group
        stop = min(first + group, len(starts))
        snapshot = checkpoints.pop()
        active = [snapshot.boundary(ids.device) if snapshot is not None else None]
        for i in range(first, stop - 1):
            active.append(advance(model, args, active[-1], starts[i], segment))
        for i in reversed(range(first, stop)):
            span = min(segment, ids.size(1) - starts[i])
            cost, velocity, norm, rate, carry = reverse(
                model, args, clean, factor, active.pop(), carry, starts[i], span
            )
            n = math.ceil(span / stride)
            ce = ce + cost
            aux = aux + velocity
            squares = squares + norm.square() * n
            hits = hits + rate * n
            anchors += n
    return ce, aux, (squares / anchors).sqrt(), hits / anchors

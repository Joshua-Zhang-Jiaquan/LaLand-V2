"""Functional recurrent memory. Each 16-token page commits one diagonal write."""

from typing import NamedTuple

import torch
from torch import nn

import model as block
from .archive import Pages
from .mass_audit import observe


class Scan(NamedTuple):
    # For queries at p, full is S_p, old is S_p excluding page p-1.
    full: torch.Tensor
    old: torch.Tensor
    prior: torch.Tensor
    final: torch.Tensor
    history: object
    log_at_read: object
    delay: object
    evicted: object


class PageGates(nn.Module):
    """A featurewise gate applies identically to the value and the positive mass."""

    def __init__(self, c):
        super().__init__()
        self.dim = (c.kv_heads, 2 * c.dh, 1)
        self.forget = self.write = None
        if c.memory in ("forget", "gated"):
            self.forget = nn.Linear(c.d_model, 2 * c.kv_heads * c.dh)
            nn.init.normal_(self.forget.weight, std=0.01)
            nn.init.constant_(self.forget.bias, 5.0)
        if c.memory in ("write", "gated"):
            self.write = nn.Linear(c.d_model, 2 * c.kv_heads * c.dh)
            nn.init.normal_(self.write.weight, std=0.01)
            nn.init.constant_(self.write.bias, 3.0)

    def forward(self, x):
        # The floor bounds the reciprocal product over a 64-page scan tile.
        def gate(layer, floor):
            if layer is None:
                return None
            value = layer(x).float().unflatten(-1, self.dim)
            return floor + (1 - floor) * torch.sigmoid(value)

        return gate(self.forget, 0.8), gate(self.write, 1e-4)


def advance(initial, writes, forget):
    """Return inclusive recurrence states with the input state at index zero."""
    if forget is None:
        # Exactly the historical addition order.
        return torch.cat((initial, writes), 1).cumsum(1)
    result = [initial]
    for w, f in zip(writes.split(64, 1), forget.split(64, 1), strict=True):
        prod = f.cumprod(1)
        result.append(prod * (result[-1][:, -1:] + (w / prod).cumsum(1)))
    return torch.cat(result, 1)


def eviction(writes, forget, previous, width, initial):
    """FIFO control. Only irrevocably evicted writes enter the delayed recurrence.

    At the read boundary p, return S_(p-width) transported to p plus each of
    the last width page contributions. Never subtract nearly equal states.
    """
    if forget is None:
        forget = torch.ones_like(writes[..., :1])
    if previous is None:
        queue = writes.new_zeros(writes.size(0), width, *writes.shape[2:])
        decay = forget.new_ones(forget.size(0), width, *forget.shape[2:])
        start = torch.zeros_like(initial)
    else:
        start, queue, decay = previous
    queue = torch.cat((queue, writes), 1)
    decay = torch.cat((decay, forget), 1)
    acc = advance(start, queue[:, :-width], decay[:, :-width])
    # Windows for p = 0,2,4,..., P-2. The latest write survives with weight one.
    window = decay[:, :-2].unfold(1, width, 2)
    suffix = window.flip(-1).cumprod(-1).flip(-1)
    delayed = acc[:, :-1:2] * suffix[..., 0]
    carry = (acc[:, -1:].clone(), queue[:, -width:].clone(), decay[:, -width:].clone())
    return carry, (delayed, queue, suffix)


def scan(per, forget, write, past=None, width=None, offload=False):
    """Scan one segment. No state depends on a later page, even transiently."""
    if past is None:
        initial = prior = torch.zeros_like(per[:, :1])
        history = delay = None
    else:
        initial, prior, history, delay = past.full, past.prior, past.history, past.delay
    writes = per if write is None else per * write
    acc = advance(initial, writes, forget)
    full = acc[:, :-1:2]
    old = acc[:, 1:-2:2]
    next_prior = acc[:, -2:-1].clone()
    if forget is not None:
        old = old * forget[:, 1:-2:2]
        next_prior = next_prior * forget[:, -1:]
    old = torch.cat((prior, old), 1)
    at_read = None
    if write is not None or forget is not None:
        # Only scalar prefixes use FP64. At 524K, subtracting two large FP32 logs
        # would otherwise erase small recent decays. Matrix state remains FP32.
        start = (
            torch.zeros_like(writes[:, :1, ..., :1], dtype=torch.float64)
            if history is None
            else history[0]
        )
        prev = None if history is None else history[1]
        if forget is None:
            logs = start.expand(-1, writes.size(1) + 1, -1, -1, -1)
        else:
            logs = torch.cat((start, forget.double().log()), 1).cumsum(1)
        factors = -logs[:, 1:] if write is None else write.double().log() - logs[:, 1:]
        history = (logs[:, -1:].clone(), Pages.append(prev, factors.cpu() if offload else factors))
        at_read = logs[:, :-1:2]
    evicted = None
    if width is not None:
        delay, evicted = eviction(writes, forget, delay, width, initial)
    return Scan(full, old, next_prior, acc[:, -1:].clone(), history, at_read, delay, evicted)


def coefficients(history, at_read, ids):
    """The part of each promoted write surviving at each query boundary."""
    if history is None:
        return None
    log_page = history[1].fetch(ids)
    valid = (ids >= 0)[..., None, None, None]
    return torch.where(valid, (log_page + at_read.unsqueeze(2)).exp().float(), 0.0)


def fifo_background(evicted, pos, read_ids):
    delayed, queue, suffix = evicted
    width = suffix.size(-1)
    # Tile resident contributions to avoid expanding all state matrices by width.
    for j in range(width):
        page_id = (pos - width + j)[None, :, None]
        keep = (~(read_ids == page_id).any(-1))[:, :, None, None, None]
        term = queue[:, j : j + 2 * pos.numel() : 2]
        if j + 1 < width:
            term = term * suffix[..., j + 1]
        delayed = delayed + term * keep
    return delayed


def partition(scan, pos, chosen, keys, values, mode, disable_sparse=False):
    """Build the shared exact and linear bank once for all layers and reveal steps."""
    recent = (pos - 1)[None, :, None].expand(chosen.size(0), -1, -1)
    read_ids = torch.cat((recent, chosen), -1)
    if disable_sparse:
        read_ids = torch.full_like(read_ids, -1)
    valid = block.valid_tokens(read_ids, 16)
    rk, rv = keys.token_read(read_ids), values.token_read(read_ids)
    count = pos[None, :].expand(chosen.size(0), -1)
    if disable_sparse or mode == "uncorrected":
        return scan.full, rk, rv, valid, count * 16
    bg = (count - (read_ids >= 0).sum(-1)) * 16
    if mode == "evicted":
        state = fifo_background(scan.evicted, pos, read_ids)
    elif mode == "subtract":
        # Additive control: remove all exact contributions in one contraction,
        # including recency. Gated use is rejected by the model configuration.
        state = scan.full - block.state_of(rk, rv, valid)
        observe(state, scan.full, bg)
    else:
        coeff = coefficients(scan.history, scan.log_at_read, chosen)
        if coeff is None:
            removed = block.state_of(rk[:, :, :, 16:], rv[:, :, :, 16:], valid[:, :, 16:])
        else:

            def selected(z):
                return z[:, :, :, 16:].unflatten(3, (2, 16)).transpose(2, 3)

            removed = (block.state_of(selected(rk), selected(rv)) * coeff).sum(2)
        state = scan.old - removed
        observe(state, scan.old, bg)
    # No background means exactly zero contribution and exactly zero gradient.
    state = torch.where((bg > 0)[:, :, None, None, None], state, 0.0)
    return state, rk, rv, valid, bg

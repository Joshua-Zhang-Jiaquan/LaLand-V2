"""Widen the existing page scan and two-page correction on generated CPU tensors."""

import math
from types import SimpleNamespace

import torch
from torch.nn import functional as F

import model
from architecture import archive, memory
from positive_online.prefix import _addresses, _inputs


def _validate(data, exact):
    if type(exact) is not bool or not isinstance(data, (list, tuple)) or len(data) not in (2, 4):
        raise ValueError("expected [k,v] or [k,v,forget,write] and a boolean exact flag")
    k, v, *gates = data
    f, w = gates or (None, None)
    if not (torch.is_tensor(k) and torch.is_tensor(v)) or any(
        t is not None and not torch.is_tensor(t) for t in (f, w)
    ):
        raise ValueError("expected tensor inputs with optional gates")
    _inputs(k, v, f, w)
    if not k.size(1) or k.size(1) % 2:
        raise ValueError("expected a positive even number of pages")
    # The native scan divides by cumulative forget products and logs both gates.
    if f is not None and (f < f.new_tensor(0.8)).any():
        raise ValueError("forget must be in [0.8, 1]")
    if w is not None and (w <= 0).any():
        raise ValueError("write must be in (0, 1]")
    return k, v, f, w


def _cuts(parts, batch, pages):
    cursor = 0
    try:
        parts = iter(parts)
    except TypeError as exc:
        raise ValueError("expected an iterable of cuts") from exc
    for part in parts:
        try:
            start, stop, pos, chosen = part
        except (ValueError, TypeError) as exc:
            raise ValueError("expected (start,stop,pos,chosen)") from exc
        if not (
            type(start) is type(stop) is int
            and start == cursor
            and start < stop <= pages
            and stop % 2 == 0
            and torch.is_tensor(pos)
            and pos.is_cpu
            and pos.dtype == torch.long
            and torch.equal(pos, torch.arange(start, stop, 2, device="cpu"))
            and torch.is_tensor(chosen)
            and chosen.shape == (batch, pos.numel(), 2)
        ):
            raise ValueError("expected contiguous even cuts, aligned boundaries and two slots")
        # Check all three IDs together, including the implicit recent page.
        _, ids = _addresses(batch, stop, pos, chosen, recent=True, one_based=False)
        yield start, stop, pos, chosen, ids
        cursor = stop
    if cursor != pages:
        raise ValueError("incomplete page coverage")


def _pages(k, v, exact):
    """Contract each 16-token page independently, including each promoted page."""
    if not exact:
        return model.state_of(k, v).double()
    # Inputs are widened once before the full and promoted paths branch.
    phi = torch.cat((k.softmax(-1), (-k).softmax(-1)), -1) * math.sqrt(k.size(-1) / 2)
    return phi.transpose(-1, -2) @ F.pad(v, (0, 1), value=1.0)


def _partition(scan, keys, values, pos, chosen, ids, dtype, exact):
    rk, rv = keys.token_read(ids), values.token_read(ids)

    def selected(t):
        return t[:, :, :, 16:].unflatten(3, (2, 16)).transpose(2, 3)

    promoted = _pages(selected(rk), selected(rv), exact)
    if scan.history is not None:
        # memory.coefficients narrows to FP32. Retain the FP64 exponent here.
        log_page = scan.history[1].fetch(chosen)
        promoted = promoted * (log_page + scan.log_at_read.unsqueeze(2)).exp()
    # Even a zero key has positive feature mass. Suppress absent lanes explicitly.
    missing = (chosen < 0)[..., None, None, None]
    removed = promoted.masked_fill(missing, 0.0).sum(2)
    bg = (pos[None] - (ids >= 0).sum(-1)) * 16
    state = torch.where((bg > 0)[..., None, None, None], scan.old - removed, 0.0)
    return state.float(), rk.to(dtype), rv.to(dtype), model.valid_tokens(ids, 16), bg


def readout(data, cuts, *, exact=False):
    """Return (FP32 background, raw K, raw V, validity, background token count).

    Both variants run memory.scan, survival factors and subtraction in FP64.
    exact=True also widens both page contractions. Subtraction can still round.
    """
    k, v, f, w = _validate(data, exact)
    keys = values = past = None
    rows = []
    for start, stop, pos, chosen, ids in _cuts(cuts, k.size(0), k.size(1)):
        x, y = k[:, start:stop], v[:, start:stop]
        if exact:
            x, y = x.double(), y.double()
        forget = None if f is None else f[:, start:stop].double()
        write = None if w is None else w[:, start:stop].double()
        keys = archive.Pages.append(keys, x)
        values = archive.Pages.append(values, y)
        scan = memory.scan(_pages(x, y, exact), forget, write, past=past)
        rows.append(_partition(scan, keys, values, pos, chosen, ids, k.dtype, exact))
        past = SimpleNamespace(
            full=scan.final, prior=scan.prior, history=scan.history, delay=scan.delay
        )
        del scan
    return tuple(torch.cat(column, 1) for column in zip(*rows, strict=True))

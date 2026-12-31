"""CPU F2 attention shape controls. Keep all projections and the FFN incremental."""

import math
from functools import partial

import torch
from torch.nn import functional as F

import model as block
from confirmation_training.binding import bind
from read_incremental import Session as Incremental, _Local
from read_time_131 import check

__all__ = ["Session", "KeyWidth", "QueryRows"]


def _attention(layer, q, k, v, bank, *, keys, rows):
    """Mirror architecture.decoder.causal_layer from RoPE output to projection input.

    The caller supplies real shifted slots [past:stop]. Its bank already
    contains the 48 fixed history lanes and previously decoded local K,V.
    """
    c = layer.c
    state, rk, rv, ok, bg = bank
    history = 3 * c.page_size
    past = ok.size(-1) - history
    stop = past + q.size(3)
    check(
        history == 48 and 0 <= past < stop <= 32 and c.adjusted and c.block_size == 32,
        "expected the F2 local bank",
    )
    # Every slot before past is a real local key by construction in _Local.
    # Recompute visible mass from the 48 history bits and the absolute slot.
    active = slice(past, stop) if rows else slice(None)
    if rows:
        q = F.pad(q, (0, 0, past, 32 - stop))
    log_c = 0.5 + 3 * torch.tanh(
        (q.float() * layer.gamma[None, None, :, None, :]).sum(-1, keepdim=True) / math.sqrt(c.dh)
    )
    with block.fp32(q):
        positions = torch.arange(32, device=q.device)
        qi = positions if rows else positions[past:stop]
        ki = positions if keys else positions[:stop]
        ok = ok[..., :history]
        exact = ok.sum(-1, keepdim=True) + qi + 1
        ratio = (exact.float() / bg.clamp_min(1)[..., None]).clamp_max(1)
        log_c = log_c + ratio.log()[:, :, None, :, None]
        g = block.gq(q.float(), c.kv_heads)
        raw = block.phi(g) @ state
        present = (bg > 0)[:, :, None, None, None]
        num = torch.where(present, raw[..., :-1], 0.0)
        mass = torch.where(present, raw[..., -1:], 1.0).clamp_min(1e-12)
        all_k = torch.cat((rk, k), 3)
        all_v = torch.cat((rv, v), 3)
        if keys and stop < 32:
            # Keep the current key in its original column. Zero fillers go
            # strictly to the right and are causally masked from every live row.
            all_k = F.pad(all_k, (0, 0, 0, 32 - stop))
            all_v = F.pad(all_v, (0, 0, 0, 32 - stop))
        scores = (g @ all_k.float().transpose(-1, -2)) / math.sqrt(c.dh)
        triangle = (ki[None, :] <= qi[:, None]).repeat(c.n_heads // c.kv_heads, 1)
        scores = scores.masked_fill(
            ~F.pad(ok, (0, len(ki)), value=True)[:, :, None, None, :], -torch.inf
        )
        scores = scores.masked_fill(~F.pad(triangle, (history, 0), value=True), -torch.inf)
        exact = F.softmax(scores, -1) @ all_v.float()
        log_a = torch.logsumexp(scores, -1, keepdim=True)
        log_f = (mass.log() + block.gq(log_c.float(), c.kv_heads)).masked_fill(~present, -torch.inf)
        total = torch.logaddexp(log_a, log_f)
        frac = (log_f - total).exp()
        y = (frac * (num / mass) + (log_a - total).exp() * exact).reshape_as(q).to(q.dtype)
    return y[..., active, :], log_c[..., active, :], frac.reshape_as(log_c)[..., active, :]


def _layer(layer, x, rot, bank, *, keys, rows):
    c = layer.c
    b, s, t, d = x.shape
    width = c.kv_heads * c.dh
    q, k, v = layer.qkv(layer.pre(x)).split((d, width, width), -1)
    q, k, v = [a.view(b, s, t, -1, c.dh).transpose(2, 3) for a in (q, k, v)]
    q, k = block.rope_rms(q, rot), block.rope_rms(k, rot)
    y, log_c, frac = _attention(layer, q, k, v, bank, keys=keys, rows=rows)
    x = x + layer.out(y.transpose(2, 3).reshape(b, s, t, d))
    a, u = layer.gate_up(layer.mid(x)).chunk(2, -1)
    x = x + layer.down(F.silu(a) * u)
    return x, (q.detach(), k.detach(), v.detach(), log_c.detach()), frac.detach().mean()


def _init(*, keys, rows):
    # Bind private copies of the two historical functions. No class changes,
    # model method replacement, dispatch interception or global assignment.
    class Local(_Local):
        _advance = bind(_Local._advance, causal_layer=partial(_layer, keys=keys, rows=rows))

    return bind(Incremental.__init__, _Local=Local)


class KeyWidth(Incremental):
    """Hold the key/value reduction at 48+32 columns with active query rows."""

    __init__ = _init(keys=True, rows=False)


class QueryRows(Incremental):
    """Restore 32 query slots per head, leaving the key width variable."""

    __init__ = _init(keys=False, rows=True)


class Session(Incremental):
    """Restore both native attention axes while caching real local KV only."""

    __init__ = _init(keys=True, rows=True)

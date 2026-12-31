"""An immutable attention layout per streamed segment, including replay."""

from contextvars import ContextVar
import math
from typing import NamedTuple

import torch
from torch.nn import functional as F

import model as block
import stream_c4
from architecture import decoder, network
from confirmation_training.binding import bind
from cycle_four import model as fourth
from cycle_three import model as aligned
from stream_c4 import row_scope
from stream_cast.candidate import require


class Layout(NamedTuple):
    log_ratio: torch.Tensor
    present: torch.Tensor
    blocked: torch.Tensor


def layout(c, ok, bg):
    """Build only from the registered validity bits and integer background count."""
    t = c.block_size
    require(
        t == 32
        and c.page_size == 16
        and c.adjusted is True
        and c.decoder == "ar"
        and c.n_heads % c.kv_heads == 0
        and ok.dtype == torch.bool
        and ok.ndim == 3
        and ok.size(-1) == 48
        and bg.shape == ok.shape[:-1]
        and bg.dtype == torch.long
        and bg.device == ok.device,
        "expected 48 historical slots and an adjusted 32-position causal block",
    )
    with block.fp32(ok):
        idx = torch.arange(t, device=ok.device)
        exact = ok.sum(-1, keepdim=True) + idx + 1
        ratio = (exact.float() / bg.clamp_min(1)[..., None]).clamp_max(1)
        triangle = (idx[None, :] <= idx[:, None]).repeat(c.n_heads // c.kv_heads, 1)
        history = ~F.pad(ok, (0, t), value=True)[:, :, None, None, :]
        future = ~F.pad(triangle, (ok.size(-1), 0), value=True)
        return Layout(
            ratio.log()[:, :, None, :, None], (bg > 0)[:, :, None, None, None], history | future
        )


# The test compares this body to the original after the listed substitutions.
def causal_layer(layer, x, rot, bank):
    """Use the original arithmetic and one masked fill for both disjoint masks."""
    c = layer.c
    b, s, t, d = x.shape
    heads = c.kv_heads
    width = heads * c.dh
    q, k, v = layer.qkv(layer.pre(x)).split((d, width, width), -1)
    q, k, v = [a.view(b, s, t, -1, c.dh).transpose(2, 3) for a in (q, k, v)]
    q, k = block.rope_rms(q, rot), block.rope_rms(k, rot)
    log_c = 0.5 + 3 * torch.tanh(
        (q.float() * layer.gamma[None, None, :, None, :]).sum(-1, keepdim=True) / math.sqrt(c.dh)
    )
    state, rk, rv, shared = bank
    with block.fp32(x):
        log_c = log_c + shared.log_ratio
        g = block.gq(q.float(), heads)
        raw = block.phi(g) @ state
        present = shared.present
        num = torch.where(present, raw[..., :-1], 0.0)
        mass = torch.where(present, raw[..., -1:], 1.0).clamp_min(1e-12)
        keys = torch.cat((rk, k), 3)
        values = torch.cat((rv, v), 3)
        scores = (g @ keys.float().transpose(-1, -2)) / math.sqrt(c.dh)
        scores = scores.masked_fill(shared.blocked, -torch.inf)
        exact = F.softmax(scores, -1) @ values.float()
        log_a = torch.logsumexp(scores, -1, keepdim=True)
        log_f = (mass.log() + block.gq(log_c.float(), heads)).masked_fill(~present, -torch.inf)
        total = torch.logaddexp(log_a, log_f)
        frac = (log_f - total).exp()
        y = (frac * (num / mass) + (log_a - total).exp() * exact).reshape_as(q).to(q.dtype)
    x = x + layer.out(y.transpose(2, 3).reshape(b, s, t, d))
    a, u = layer.gate_up(layer.mid(x)).chunk(2, -1)
    x = x + layer.down(F.silu(a) * u)
    return x, (q.detach(), k.detach(), v.detach(), log_c.detach()), frac.detach().mean()


# Layer checkpoint arguments expose all leaves to the native pytree machinery.
# Never close over a bank or cache a layout by position across different rows.
_denoise = bind(decoder.ar_denoise, causal_layer=causal_layer)
_active = ContextVar("cycle_four_layout_reader", default=None)


class _Entry:
    def _segment(self, ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy):
        # Check the original flags before stream_c4's retention mode changes ck.
        enabled = self.training and torch.is_grad_enabled() and ck and policy is None
        if enabled:
            require(
                ids.ndim == 2
                and len(ids) == 1
                and 0 < ids.size(1) <= 4096
                and teacher is None
                and evidence is None,
                "expected one streamed cycle-four training row",
            )
        token = _active.set(self if enabled else None)
        try:
            return super()._segment(
                ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy
            )
        finally:
            # Non-reentrant replay may stop before returning from the segment.
            _active.reset(token)


class _Shared(network.Model):
    _layout = staticmethod(layout)

    def denoise(self, noisy, t, rot, plan, bank, ck=False, keep_body=0, streamed=False):
        if _active.get() is not self:
            return super().denoise(noisy, t, rot, plan, bank, ck, keep_body, streamed)
        require(
            len(bank) == 6
            and type(bank[5]) is aligned.Address
            and keep_body == 0
            and ck == streamed
            and self.cfg.alignment
            and self.cfg.retrieval == "lexical",
            "unexpected cycle-four decoder",
        )
        state, rk, rv, ok, bg, _ = bank
        shared = self._layout(self.cfg, ok, bg)
        return _denoise(
            self,
            noisy,
            rot,
            plan,
            (state, rk, rv, shared),
            ck,
            keep_body,
            network.stream_checkpoint if streamed else None,
        )


# Keep aligned.Model.denoise above _Shared so alignment runs after the causal stack.
class _Native(_Entry, aligned.Model, _Shared):
    pass


class _Cast(_Entry, stream_c4.Cast, _Shared):
    pass


class _Retain(_Entry, stream_c4.Retain, _Shared):
    pass


class _Both(_Entry, stream_c4.Both, _Shared):
    pass


# Select a private wrapped class even for the otherwise unwrapped native mode.
_variants = dict(layout=_Native, cast=_Cast, retain=_Retain, both=_Both)
_build = bind(stream_c4.make, MODES=tuple(_variants), CLASSES=_variants)


def make(arm, mode="native", size="tiny", *, ce_chunk=None):
    """Compare with stream_c4.make using exactly the same arguments and row scope."""
    require(
        arm in fourth.ARMS and mode in stream_c4.MODES and size in ("tiny", "200m"),
        "unsupported layout comparison",
    )
    return _build(arm, "layout" if mode == "native" else mode, size, ce_chunk=ce_chunk)

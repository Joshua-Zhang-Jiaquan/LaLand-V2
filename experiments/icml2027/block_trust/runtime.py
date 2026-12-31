"""Inference reference for DESIGN.md. No change to training or deployed decoding.

A includes the trained pointer. B uses the same hidden state with only the
vocabulary head. Start each stream's 32-token block at zero FP32 log odds.
Predict first, then gather both experts' log scores for the *same* emitted ID
and call update. The caller owns the state and resets it on block boundaries.
"""

import torch
from torch.nn import functional as F

BLOCK = 32


def _fp32(x):
    if not isinstance(x, torch.Tensor) or not x.is_floating_point():
        raise ValueError("expected floating-point log scores")
    return x.float()


def _state(log_odds, like):
    s = _fp32(log_odds)
    if s.shape != like.shape or s.device != like.device:
        raise ValueError("expected one log-odds scalar per prediction")
    return s


def _weights(log_odds, like):
    s = _state(log_odds, like)
    # Computing log(1 - sigmoid(s)) loses the minor channel even for s=20.
    return F.logsigmoid(s), F.logsigmoid(-s)


def _evidence(a, b):
    a, b = _fp32(a), _fp32(b)
    if a.shape != b.shape or a.device != b.device:
        raise ValueError("unaligned observations")
    if not (torch.isfinite(a) & torch.isfinite(b) & (a <= 0) & (b <= 0)).all():
        raise ValueError("expected finite emitted log probabilities")
    return a, b


@torch.inference_mode()
def mix(log_odds, log_a, log_b):
    """Blend normalized log distributions [..., vocabulary] at pre-emission odds."""
    a, b = _fp32(log_a), _fp32(log_b)
    if a.ndim < 1 or not a.size(-1) or a.shape != b.shape or a.device != b.device:
        raise ValueError("expected aligned log distributions")
    u, v = _weights(log_odds, a[..., 0])
    return torch.logaddexp(u[..., None] + a, v[..., None] + b)


@torch.inference_mode()
def update(log_odds, emitted_a, emitted_b):
    """Return the next FP32 state within a block, leaving the old state untouched."""
    a, b = _evidence(emitted_a, emitted_b)
    return _state(log_odds, a) + (a - b)


@torch.inference_mode()
def teacher_forced(emitted_a, emitted_b):
    """Return pre-update log odds and mixture log probability for each observation.

    The final axis starts at slot zero. Each leading index is an independent
    stream. A partial last block is allowed. Never subtract the current token
    from an inclusive scan, which could leak rounding error into its prediction.
    """
    a, b = _evidence(emitted_a, emitted_b)
    if a.ndim < 1 or not a.size(-1):
        raise ValueError("expected a nonempty token axis")
    n = a.size(-1)
    changes = F.pad(a - b, (0, -n % BLOCK)).unflatten(-1, (-1, BLOCK))
    prefix = F.pad(changes[..., :-1].cumsum(-1), (1, 0))
    s = prefix.flatten(-2)[..., :n]
    u, v = _weights(s, a)
    return s, torch.logaddexp(u + a, v + b)


@torch.inference_mode()
def fuse(log_odds, terms):
    """Equivalent sparse gate on selected CopyHead Terms, before pooling IDs.

    A = keep * B + copy * pointer. Only the two scalar masses change.
    The pointer, including duplicate source IDs, stays exactly the same.
    """
    u, v = _weights(log_odds, terms.log_keep)
    keep = torch.logaddexp(u + terms.log_keep.float(), v)
    copy = u + terms.log_copy.float()
    # Preserve an exact identity on all-masked addresses.
    return terms._replace(log_keep=keep.masked_fill(torch.isneginf(copy), 0.0), log_copy=copy)


@torch.inference_mode()
def score_slots(model, h, bank, selection, log_odds, *, copy=True):
    """Return (mixture, A, B) log distributions for a small tile of AR slots.

    This dense reference exposes both scores for update and shares a single
    vocabulary projection and the reader's duplicate-aware pointer. For a
    decoder that accepts precomputed Terms, fuse gives the same effective
    gate without materializing a second vocabulary distribution.
    """
    if model.training or model.cfg.decoder != "ar":
        raise ValueError("expected an autoregressive reader in evaluation mode")
    if type(selection) is int:
        selection = (slice(None), slice(None), selection)
    raw = model.logits(h[selection])
    b = F.log_softmax(raw.float(), -1)
    if not copy or model.copy_head is None or len(bank) == 5:
        _state(log_odds, b[..., 0])
        return b, b, b
    combined = model.copy_head.combine(raw, h, bank[5], selection)
    # Match the normalization used by cross_entropy in the paired scorer.
    a = F.log_softmax(combined.float(), -1)
    return mix(log_odds, a, b), a, b

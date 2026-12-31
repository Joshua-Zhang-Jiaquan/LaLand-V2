"""Two alignment hypotheses in one causal vocabulary/pointer prediction."""

import math

import torch
from torch.nn import functional as F

from architecture.copy_read import Terms


def _promote(x):
    if not isinstance(x, torch.Tensor) or not x.is_floating_point():
        raise ValueError("expected floating scores")
    return x if x.dtype in (torch.float64, torch.float32) else x.float()


def _channels(x):
    x = _promote(x)
    if x.ndim < 2 or x.shape[-1] != 2 or x.shape[-2] < 1:
        raise ValueError(
            "expected nonempty blocks ending in positions and two channels"
        )
    return x


def odds_to_weights(difference):
    """difference is the log likelihood ratio in favor of B."""
    d = _promote(difference)
    return torch.stack((-F.softplus(d), -F.softplus(-d)), dim=-1)


def posterior(x, *, fixed=False):
    """Return prefix-only log weights. The slot axis starts afresh for each block."""
    x = _channels(x)
    if fixed:
        return torch.full_like(x, -math.log(2))
    # Work with likelihood ratios to cancel any shared vocabulary normalizer.
    change = x[..., :-1, 0] - x[..., :-1, 1]
    return odds_to_weights(F.pad(change.cumsum(-1), (1, 0)))


def losses(x, *, fixed=False):
    x = _channels(x)
    center = x.amin(-1).detach()
    return center - torch.logsumexp(
        posterior(x, fixed=fixed) + (center[..., None] - x), dim=-1
    )


def block_loss(x):
    """Vectorized teacher-forced loss. Sum within each block before mixing."""
    totals = _channels(x).sum(-2)
    # Center before normalization so even a very large tie gives half a
    # gradient to each hypothesis when log(2) is below a single FP32 ulp.
    center = totals.amin(-1).detach()
    return center + (math.log(2) - torch.logsumexp(center[..., None] - totals, dim=-1))


def _add(a, b):
    """Avoid the undefined derivative of logaddexp(-inf,-inf) on empty supports."""
    empty = torch.isneginf(a) & torch.isneginf(b)
    z = torch.logaddexp(a.masked_fill(empty, 0.0), b.masked_fill(empty, 0.0))
    return z.masked_fill(empty, -torch.inf)


def fuse(a, b, log_weights):
    """Return the exact two-component mixture on a shared source and vocabulary.

    Only the 32 source probabilities change. Duplicate IDs are pooled later
    by the same copy head as in the single-hypothesis path.
    """
    weights = _promote(log_weights)
    if weights.ndim < 1 or weights.size(-1) != 2:
        raise ValueError("expected two weights per slot")
    shape = weights.shape[:-1]
    if any(
        v.log_keep.shape != shape
        or v.log_copy.shape != shape
        or v.pointer.shape != (*shape, 32)
        for v in (a, b)
    ):
        raise ValueError("unaligned mixture terms")
    u, v = weights.unbind(-1)
    keep = _add(u + a.log_keep, v + b.log_keep)
    p = u + a.log_copy
    q = v + b.log_copy
    mass = _add(p, q)
    inactive = torch.isneginf(mass)
    joint = _add(p[..., None] + a.pointer, q[..., None] + b.pointer)
    pointer = joint - mass.masked_fill(inactive, 0.0)[..., None]
    return Terms(torch.where(inactive[..., None], a.pointer, pointer), keep, mass)

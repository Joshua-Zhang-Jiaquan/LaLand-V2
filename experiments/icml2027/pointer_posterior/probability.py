"""Probability arithmetic on the shared vocabulary plus two sparse lists."""

from typing import NamedTuple
import math

import numpy as np
import torch

from donor_65.members import require


class Channel(NamedTuple):
    ids: torch.Tensor
    log_pointer: torch.Tensor
    log_keep: torch.Tensor
    log_copy: torch.Tensor


def select(terms, read, mask):
    require(
        mask.dtype == torch.bool and mask.shape == terms.log_copy.shape, "wrong mask"
    )
    keep = terms.log_keep[mask].double()
    copy = terms.log_copy[mask].double()
    z = torch.logaddexp(keep, copy)
    ids = read.ids.unsqueeze(2).expand_as(terms.pointer)[mask]
    valid = read.valid.unsqueeze(2).expand_as(terms.pointer)[mask]
    logits = terms.pointer[mask].double().masked_fill(~valid, -torch.inf)
    require(
        valid.any(1).all()
        and torch.isfinite(z).all()
        and torch.isfinite(logits[valid]).all(),
        "empty or invalid copy readout",
    )
    return Channel(ids, logits.log_softmax(-1), keep - z, copy - z)


def observed(vocab_y, channels, y):
    require(
        y.shape == vocab_y.shape == channels.log_copy.shape
        and y.dtype == torch.long
        and vocab_y.dtype == torch.float64,
        "wrong observed token",
    )
    same = channels.ids == y[:, None]
    pooled = channels.log_pointer.masked_fill(~same, -torch.inf).logsumexp(-1)
    loss = -torch.logaddexp(channels.log_keep + vocab_y, channels.log_copy + pooled)
    require(torch.isfinite(loss).all() and (loss >= -1e-10).all(), "invalid prediction")
    return loss


def dense(vocab, channel):
    """Literal dense reference, using scatter addition even for repeated IDs."""
    out = vocab * channel.log_keep.exp()[:, None]
    return out.scatter_add_(
        1, channel.ids, (channel.log_copy[:, None] + channel.log_pointer).exp()
    )


def combine(vocab, a, b, s):
    """One projection and at most 64 sparse entries, coalescing duplicate IDs."""
    require(
        s.shape == a.log_copy.shape == b.log_copy.shape and s.dtype == torch.float64,
        "wrong prior odds",
    )
    left, right = torch.sigmoid(-s), torch.sigmoid(s)
    base = left * a.log_keep.exp() + right * b.log_keep.exp()
    out = vocab * base[:, None]
    for weight, ch in ((left, a), (right, b)):
        out.scatter_add_(
            1, ch.ids, (weight * ch.log_copy.exp())[:, None] * ch.log_pointer.exp()
        )
    return out


def trajectory(a, b):
    """Each row is a block, each column a realized token. Restart for every suffix."""
    require(
        a.shape == b.shape
        and a.ndim == 2
        and 0 not in a.shape
        and all(
            y.dtype == np.float64 and np.isfinite(y).all() and y.min() >= -1e-10
            for y in (a, b)
        ),
        "invalid losses",
    )
    logratio = a - b
    # Disjoint output arrays avoid subtracting the current token from an inclusive sum.
    full = np.zeros(a.shape, dtype=np.float64)
    local = np.zeros_like(a)
    full.ravel()[1:] = np.cumsum(logratio.ravel()[:-1])
    local[:, 1:] = np.cumsum(logratio[:, :-1], axis=1)

    def mix(s):
        return np.logaddexp(0, s) - np.logaddexp(-a, s - b)

    result = dict(
        cued=a,
        alternate=b,
        static=mix(np.zeros_like(a)),
        reset=mix(local),
        posterior=mix(full),
    )
    for key in ("posterior", "reset"):
        dim = None if key == "posterior" else 1
        total = result[key].sum(axis=dim)
        left, right = a.sum(axis=dim), b.sum(axis=dim)
        bound = np.log(2.0) - np.logaddexp(-left, -right)
        loss = total - np.minimum(left, right)
        require(
            np.max(np.abs(bound - total)) < 1e-9
            and np.min(loss) >= -1e-9
            and np.max(loss) <= math.log(2.0) + 1e-9,
            "posterior probability mismatch",
        )
    return result, full

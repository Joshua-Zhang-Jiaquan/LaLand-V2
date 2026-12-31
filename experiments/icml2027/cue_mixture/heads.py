"""Score two alignment hypotheses with a shared decoder and vocabulary projection."""

import torch

from architecture.copy_read import Terms
from relay_alignment.cue import relay
from . import _add, block_loss, fuse, odds_to_weights


def _adjust(base, confidence, offset):
    score = base.pointer + offset.float()
    evidence = score.logsumexp(-1)
    copy = base.log_copy + confidence * evidence
    total = torch.logaddexp(base.log_keep, copy)
    return Terms(score - evidence[..., None], base.log_keep - total, copy - total)


def channels(m, h, read, current):
    """One neural key/query calculation, one new alignment and no decoder call."""
    d = m.cfg.d_model
    if h.shape[:-1] != current.shape or h.size(-1) != d + 32 or m.cfg.decoder != "ar":
        raise ValueError("expected the trained alignment-adjusted AR hidden states")
    active, cue = relay(
        read.recent, read.ids.unflatten(-1, (2, 16)), read.valid.unflatten(-1, (2, 16))
    )
    hidden = h[..., :d]
    head = m.copy_head
    # With only d channels the trained implementation returns its unadjusted
    # evidence posterior. Reuse the base pointer and its gate in both branches.
    base = head.terms(hidden, read)
    confidence = torch.tanh(head.reliability(hidden).float()).squeeze(-1)
    other = head.adjustment(hidden, cue, current, read)
    return (
        active,
        _adjust(base, confidence, h[..., d:]),
        _adjust(base, confidence, other),
    )


def target(term, ids, valid, label, vocab_log):
    """Log likelihood on an observed ID. Pool all copies at duplicate source slots."""
    match = (ids == label[..., None]) & valid
    score = torch.logsumexp(term.pointer.masked_fill(~match, -1e30), -1)
    return _add(term.log_keep + vocab_log, term.log_copy + score)


def teacher(m, h, read, clean, vocab_nll):
    """Differentiable loss of all fully observed blocks, with the parent CE tile."""
    if vocab_nll.shape != clean.shape or clean.ndim != 3 or clean.size(-1) != 32:
        raise ValueError("expected one vocabulary NLL per token")
    active, a, b = channels(m, h, read, clean)
    x = -torch.stack(
        [
            target(t, read.ids.unsqueeze(2), read.valid.unsqueeze(2), clean, -vocab_nll)
            for t in (a, b)
        ],
        -1,
    )
    loss = torch.where(active, block_loss(x), x[..., 0].sum(-1))
    return loss, x, active


def at(terms, slot):
    return Terms(*(v[:, 0, slot] for v in terms))


def choose(raw, read, distribution):
    """Greedy emission using one log-vocabulary vector and 32 source probabilities.

    The top keep-adjusted vocabulary ID and the source IDs contain every
    possible winner: off-support scores all receive the identical keep offset.
    Explicitly choose the lowest token ID on a tie to match torch.argmax.
    """
    if raw.ndim != 2 or raw.size(0) != 1:
        raise ValueError("only one decoding stream per call")
    ids = read.ids[:, 0, :].masked_fill(~read.valid[:, 0, :], 0)
    valid = read.valid[:, 0, :]
    # Rounding the common keep offset can introduce a tie absent in raw.
    best_base = (raw + distribution.log_keep[..., None]).argmax(-1, keepdim=True)
    possible = torch.cat([best_base, ids], dim=-1)
    base = raw.gather(-1, possible)
    expanded = Terms(
        distribution.pointer.unsqueeze(1),
        distribution.log_keep.unsqueeze(1),
        distribution.log_copy.unsqueeze(1),
    )
    logp = target(expanded, ids.unsqueeze(1), valid.unsqueeze(1), possible, base)
    # Reproduce the FP32 scatter arithmetic of CopyHead.combine.
    original = base + distribution.log_keep[..., None]
    logp = original + (logp - original)
    best = logp.amax(-1, keepdim=True)
    choice = possible.masked_fill(logp != best, raw.size(1)).amin(-1)
    return choice, best.squeeze(-1)


def mix(a, b, odds, active, fixed=False):
    """One scalar log likelihood ratio per block, reset to zero before slot 0."""
    weights = odds_to_weights(torch.zeros_like(odds) if fixed else odds)
    c = fuse(a, b, weights)
    return Terms(
        *(
            torch.where(active.unsqueeze(-1) if i == 0 else active, z, u)
            for i, (u, z) in enumerate(zip(a, c, strict=True))
        )
    )


def observe(raw, read, token, a, b):
    """Update only after deciding the conditional predictive distribution."""
    vocab = raw.gather(-1, token[:, None]).squeeze(-1)
    return torch.stack(
        [
            target(t, read.ids[:, 0, :], read.valid[:, 0, :], token, vocab)
            for t in (a, b)
        ],
        dim=-1,
    )

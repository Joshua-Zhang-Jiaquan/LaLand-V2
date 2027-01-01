"""Extract four scores from an existing token loss after causal decoding.

An offline reference for a single answer slot. Input checks synchronize on device.
There is no reader hook, generator, or production training entry point.
"""

import torch


def require(ok):
    if not ok:
        raise ValueError("bad answer-slot inputs")


def corrected_scores(
    logits, gold_nll, choices, column, *, ids, valid, pointer, log_keep, log_copy
):
    """Return four log probabilities up to one common additive row offset.

    logits is the vocabulary CE row. gold_nll is that same, differentiable,
    unweighted pre-pointer CE at choices[column]. Pass one slot from the same
    CopyHead.terms call and its 32 historical IDs. The caller owns provenance.
    """
    require(type(column) is int and 0 <= column < 4)
    require(
        all(
            isinstance(t, torch.Tensor)
            for t in (
                logits,
                gold_nll,
                choices,
                ids,
                valid,
                pointer,
                log_keep,
                log_copy,
            )
        )
    )
    require(
        logits.ndim == 1
        and logits.numel() >= 4
        and logits.dtype in (torch.float64, torch.float32)
    )
    require(
        choices.shape == (4,)
        and choices.dtype == ids.dtype == torch.long
        and valid.dtype == torch.bool
        and ids.shape == valid.shape == pointer.shape == (32,)
    )
    require(gold_nll.shape == log_keep.shape == log_copy.shape == ())
    require(
        all(
            t.device == logits.device
            for t in (choices, ids, valid, pointer, gold_nll, log_keep, log_copy)
        )
    )
    require(
        all(t.dtype == logits.dtype for t in (gold_nll, pointer, log_keep, log_copy))
    )
    require(not logits.requires_grad or gold_nll.requires_grad)
    require(
        choices.unique().numel() == 4
        and (choices >= 0).all()
        and (choices < logits.numel()).all()
    )
    require(((~valid) | ((ids >= 0) & (ids < logits.numel()))).all())
    selected = logits.index_select(0, choices)
    require(
        torch.isfinite(selected).all() and torch.isfinite(gold_nll) and gold_nll >= 0
    )
    require(torch.isfinite(log_keep) and log_keep <= 0)
    if not bool(valid.any()):
        require(log_keep == 0 and torch.isneginf(log_copy))
        return selected
    require(torch.isfinite(log_copy) and log_copy <= 0)
    require(torch.isfinite(pointer[valid]).all() and (pointer[valid] <= 0).all())
    require(torch.logaddexp(log_keep, log_copy).abs() < 1e-5)
    require(torch.logsumexp(pointer[valid], dim=0).abs() < 1e-5)
    match = (choices[:, None] == ids[None, :]) & valid[None, :]
    seen = match.any(-1)
    if not bool(seen.any()):
        return selected
    # Supply a finite reduction input for each unsupported column.
    masked = pointer[None, :].expand_as(match).masked_fill(~match, -torch.inf)
    grouped = torch.logsumexp(torch.where(seen[:, None], masked, 0.0), dim=-1)
    log_z = gold_nll + selected[column]
    correction = (log_copy - log_keep) + log_z + grouped
    return torch.where(seen, torch.logaddexp(selected, correction), selected)

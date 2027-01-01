"""First-token assignment objective for one or more ordered quartets."""

from itertools import permutations

import torch

__all__ = ["quartet_loss", "distributed_loss"]
_PERMS = tuple(permutations(range(4)))
_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _scores(x):
    _check(
        isinstance(x, torch.Tensor)
        and x.layout == torch.strided
        and x.dtype in _DTYPES
        and x.device.type != "meta",
        "expected dense floating-point scores",
    )
    _check(bool(torch.isfinite(x.detach()).all()), "scores must be finite")


def _loss(x):
    x = x if x.dtype == torch.float64 else x.float()
    relative = x - x.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
    # Expand views only. Each permutation selects exactly one entry from each prompt.
    batch = x.shape[:-2]
    order = torch.tensor(_PERMS, device=x.device, dtype=torch.long)
    choices = relative.unsqueeze(-3).expand(*batch, 24, 4, 4)
    index = order.unsqueeze(-1).expand(*batch, 24, 4, 1)
    totals = choices.gather(-1, index).squeeze(-1).sum(-1)
    # Stable logsumexp. Remove one exact maximum before summing, preserving
    # log1p's small positive loss even when the identity strongly dominates.
    peak, which = totals.max(-1, keepdim=True)
    rest = (totals - peak).scatter(-1, which, -torch.inf)
    return peak.squeeze(-1) + torch.log1p(rest.exp().sum(-1))


def quartet_loss(log_scores):
    """Return one assignment NLL per [..., 4, 4] input, with diagonal truth.

    Rows index prompts. Columns must be the same four distinct first-token IDs,
    ordered by the prompt whose answer begins with that ID. The caller checks
    ID uniqueness and alignment before passing scores. Use FP64 for doubles,
    otherwise FP32. No averaging across prompts or batch axes is performed.
    """
    _scores(log_scores)
    _check(log_scores.shape[-2:] == (4, 4), "expected [..., 4, 4] scores")
    return _loss(log_scores)


def distributed_loss(gathered, owners, rank, local):
    """Return (world-scaled live scalar, detached unscaled scalar) on every rank.

    Supply the same detached [world, 4] table and ordered owner tuple on each
    rank in a single microstep. Each owner supplies its matching live [4] row.
    Other ranks supply a finite differentiable dummy [4] connected to the local
    model. They receive zero derivative. DDP must average over the full world
    exactly once. These functions perform no communication.
    """
    _scores(gathered)
    _scores(local)
    _check(
        gathered.shape in ((4, 4), (8, 4)) and not gathered.requires_grad,
        "expected a detached [4 or 8, 4] score table",
    )
    world = gathered.shape[0]
    _check(
        type(owners) is tuple
        and len(owners) == 4
        and all(type(r) is int and 0 <= r < world for r in owners)
        and len(set(owners)) == 4
        and type(rank) is int
        and 0 <= rank < world,
        "expected four distinct ordered owners and a valid rank",
    )
    _check(
        local.shape == (4,)
        and local.requires_grad
        and torch.is_grad_enabled()
        and local.device == gathered.device
        and (
            local.dtype == gathered.dtype
            or (
                local.dtype in (torch.float16, torch.bfloat16)
                and gathered.dtype == torch.float32
            )
        ),
        "expected a compatible live [4] row under grad mode",
    )
    live = local.to(gathered.dtype)
    if rank in owners:
        _check(
            torch.equal(live.detach(), gathered[rank]), "stale or misordered live row"
        )
    matrix = torch.stack([live if r == rank else gathered[r] for r in owners])
    value = _loss(matrix)
    if rank not in owners:
        # Zero before reducing so large dummy values cannot overflow their sum.
        value = value + (live.to(value.dtype) * 0).sum()
    return value * world, value.detach()

"""Small differentiable reference for one head. No model, data or runtime dependency beyond PyTorch."""

import math
from typing import NamedTuple

import torch
from torch import Tensor


def feature(x: Tensor) -> Tensor:
    """Positive feature map of dimension 2d."""
    return torch.cat([x.softmax(-1), (-x).softmax(-1)], -1) * math.sqrt(x.shape[-1] / 2)


def augmented(v: Tensor) -> Tensor:
    return torch.cat([v, torch.ones_like(v[..., :1])], dim=-1)


class Plan(NamedTuple):
    remaining: Tensor
    keys: Tensor
    values: Tensor
    count: int


def prepare(keys, values, log_decay, write, selected, *, exclude_on_write=False):
    """Read committed tokens in time order and remove selected surviving writes.

    Shapes are [n,d], [n,v], [n,2d], [n], [r]. Use FP64 for the oracle.
    The selected token indices may be the expansion of a set of page IDs.
    All inputs include only the committed prefix. The active block arrives later.
    exclude_on_write replays the prefix for a known selection to avoid cancellation.
    """
    n, d = keys.shape
    if keys.dtype not in (torch.float32, torch.float64):
        raise ValueError("Accumulate in at least FP32")
    if (
        values.ndim != 2
        or values.shape[0] != n
        or log_decay.shape != (n, 2 * d)
        or write.shape != (n,)
    ):
        raise ValueError("Incompatible state dimensions")
    if any(
        x.device != keys.device or x.dtype != keys.dtype or not torch.isfinite(x).all()
        for x in (keys, values, log_decay, write)
    ):
        raise ValueError("Use matching finite floating point inputs")
    if (log_decay > 0).any() or (write <= 0).any():
        raise ValueError("Expected nonpositive log decay and positive writes")
    if (
        selected.ndim != 1
        or selected.dtype != torch.long
        or selected.device != keys.device
    ):
        raise ValueError("Use one vector of integer indices on the same device")
    if (
        (selected < 0).any()
        or (selected >= n).any()
        or len(selected.unique()) != len(selected)
    ):
        raise ValueError("Indices must be distinct and inside the prefix")

    state = keys.new_zeros(2 * d, values.shape[-1] + 1)
    clock = keys.new_zeros(2 * d)
    stamps = {}
    keep = set(selected.tolist())
    for i in range(n):
        clock = clock + log_decay[i]
        state = log_decay[i].exp()[:, None] * state
        if not (exclude_on_write and i in keep):
            state = state + torch.outer(
                write[i] * feature(keys[i]), augmented(values[i])
            )
        if i in keep:
            stamps[i] = clock
    count = n - len(selected)
    if not count:
        state = torch.zeros_like(state)
    elif keep and not exclude_on_write:
        stamp = torch.stack([stamps[i] for i in selected.tolist()])
        surviving = (
            (clock - stamp).exp() * write[selected, None] * feature(keys[selected])
        )
        state = state - surviving.T @ augmented(values[selected])
        if (state[:, -1] <= 0).any():
            raise ArithmeticError(
                "Lost positive mass in subtraction. Recompute in higher precision."
            )
    return Plan(state, keys[selected], values[selected], count)


def read(plan, query, active_keys, active_values, log_scale):
    """Recompute scores for each diffusion pass. log_scale has one value per query."""
    if log_scale.shape != (len(query),):
        raise ValueError("Expected one log scale per query")
    keys = torch.cat([plan.keys, active_keys])
    values = torch.cat([plan.values, active_values])
    if len(keys) == 0:
        raise ValueError("The exact partition requires at least one key")
    scores = query @ keys.T / math.sqrt(query.shape[-1])
    exact = scores.softmax(-1) @ values
    if plan.count == 0:
        return exact
    linear = feature(query) @ plan.remaining
    mass = linear[:, -1:]
    if (mass <= 0).any():
        raise ArithmeticError("Linear mass must be positive")
    weights = torch.cat(
        [mass.log() + log_scale[:, None], scores.logsumexp(-1, keepdim=True)], -1
    ).softmax(-1)
    return weights[:, :1] * (linear[:, :-1] / mass) + weights[:, 1:] * exact


def pair_policy(scores, valid):
    """One differentiable distribution over distinct unordered page pairs per prefix."""
    if scores.ndim != 2 or valid.shape != scores.shape or valid.dtype != torch.bool:
        raise ValueError("Expected scores and a matching Boolean candidate mask")
    pairs = torch.triu_indices(
        scores.size(1), scores.size(1), offset=1, device=scores.device
    ).T
    legal = valid[:, pairs].all(-1)
    if not legal.any(1).all():
        raise ValueError(
            "Use all available pages directly if fewer than two are eligible"
        )
    logits = scores[:, pairs].sum(-1).masked_fill(~legal, -torch.inf)
    return pairs, logits.log_softmax(-1)


def paired_surrogate(logp, action, sampled, recent):
    """One sampled pair per row and a common corruption for both costs [batch, steps]."""
    if (
        sampled.ndim != 2
        or sampled.shape != recent.shape
        or sampled.size(0) != logp.size(0)
    ):
        raise ValueError("Expected matched per-pass costs")
    if action.shape != (len(logp),):
        raise ValueError("Expected one sampled index per row")
    chosen = logp.gather(1, action[:, None]).squeeze(1)
    if not torch.isfinite(chosen).all():
        raise ValueError("Invalid pair")
    return (chosen * (sampled - recent).detach().mean(1)).mean()

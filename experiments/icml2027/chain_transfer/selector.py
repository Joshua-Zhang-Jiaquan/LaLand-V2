"""A prefix-only choice between the existing pair and its first page.

Neither branch queries the archive again. Address predictions are produced on
the chosen support only. A separate offline fitting path labels disagreements.
"""

import torch
from chain_pointer.reader import Pair

FEATURES = 16
RIDGE = 1e-3


def overlap(a, b):
    """Directional counts of overlapping n-grams and the maximum exact run."""
    active = (a[:, :, None] == b[:, None, :]) & (a[:, :, None] >= 0)
    runs = torch.zeros_like(active, dtype=torch.long)
    # The grid is fixed at 16 x 16. No values, absolute offsets or task labels.
    for end in range(16):
        runs[:, end] = active[:, end].long()
        if end:
            runs[:, end, 1:] *= 1 + runs[:, end - 1, :-1]
    best = runs.amax(-1)
    return torch.stack([*( (best >= n).sum(-1) for n in (1, 2, 3, 4) ), best.amax(-1)], -1)


def features(pair):
    if pair.visible.shape != (len(pair.positions), 16) or pair.tokens.shape != (
        len(pair.positions), 2, 16
    ) or pair.positions.shape != (len(pair.visible), 2):
        raise ValueError("wrong pair shape")
    first, other = pair.tokens.unbind(1)
    a, b = pair.positions.unbind(1)
    return torch.cat([
        overlap(pair.visible, first), overlap(pair.visible, other),
        overlap(first, other), (a > b).long()[:, None],
    ], dim=1).double()


def fit(x, pair_right, first_right):
    """Penalized Bernoulli loss on exact-answer disagreements, no tuning split."""
    if (
        x.ndim != 2 or x.shape[1] != FEATURES or x.dtype != torch.float64
        or pair_right.shape != first_right.shape or pair_right.shape != x.shape[:1]
        or pair_right.dtype != torch.bool or first_right.dtype != torch.bool
        or not torch.isfinite(x).all()
    ):
        raise ValueError("invalid gate training observations")
    informative = pair_right != first_right
    y = pair_right[informative].double()
    if not (torch.any(y == 0) and torch.any(y == 1)):
        raise ValueError("need both directions of disagreement")
    active = x[informative]
    mean = active.mean(0)
    std = active.std(dim=0, unbiased=False).clamp_min(.05)
    z = torch.cat((torch.ones_like(y[:, None]), (active - mean) / std), dim=1)
    coef = z.new_zeros(FEATURES + 1)
    penalty = RIDGE * torch.eye(len(coef), dtype=z.dtype)
    for _ in range(25):
        p = (z @ coef).sigmoid()
        grad = z.T @ (p - y) / len(y) + penalty @ coef
        hess = (z.T * (p * (1 - p))) @ z / len(y) + penalty
        coef -= torch.linalg.solve(hess, grad)
    if not torch.isfinite(coef).all() or grad.abs().max() > 1e-7:
        raise ValueError("gate optimizer did not converge")
    # Fold normalization into an affine function over integer features.
    weights = coef[1:] / std
    return torch.cat(((coef[0] - weights @ mean).view(1), weights))


def apply(pair, weights):
    if weights.shape != (FEATURES + 1,) or not torch.isfinite(weights).all():
        raise ValueError("invalid selector")
    use = (features(pair) @ weights[1:] + weights[0]) > 0
    use &= pair.positions[:, 1] >= 0
    # Never mutate an already prepared prefix. Mask the second source before
    # the pointer. No additional likelihood or label feeds into the decision.
    tokens, positions = pair.tokens.clone(), pair.positions.clone()
    tokens[~use, 1] = -1
    positions[~use, 1] = -1
    return Pair(pair.visible, tokens, positions), use

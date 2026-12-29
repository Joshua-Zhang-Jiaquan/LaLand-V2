"""Separate fitting of exact-copy probabilities and held-out selection of a cutoff."""

from dataclasses import replace
import math
from typing import NamedTuple
import torch
from .gate import Evidence, Rule, observe


class Outcome(NamedTuple):
    info: Evidence
    correct: torch.Tensor
    unreachable: torch.Tensor


@torch.no_grad()
def label(reader, sample):
    # Obtain the full prediction before exposing reference continuation IDs.
    _, choices, info = observe(reader, sample.pair)
    if choices.shape != sample.answer.shape:
        raise ValueError("the trial must score all trained destination slots")
    correct = info.complete & (choices == sample.answer).all(-1)
    support = sample.answer[..., None] == sample.pair.tokens.flatten(1)[:, None]
    available = support & sample.pair.valid.flatten(1)[:, None]
    unreachable = ~available.any(-1).all(-1)
    assert not (correct & unreachable).any()
    return Outcome(info, correct, unreachable)


def pool(values):
    info, y, z = zip(*values, strict=True)
    return Outcome(
        Evidence(*(torch.cat(x) for x in zip(*info, strict=True))), torch.cat(y), torch.cat(z)
    )


def fit(method, sample, ridge=0.002):
    """Regularized Bernoulli fit conditional on availability of a full candidate."""
    if method == "product":
        return Rule(method, [], [], [], 0.0)
    active = sample.info.complete
    labels = sample.correct[active].double()
    if not 0 < float(labels.sum()) < len(labels):
        raise ValueError("both classes needed for fitting")
    x = sample.info.table(method)[active]
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(0.02)
    features = torch.cat((torch.ones_like(x[:, :1]), (x - mean) / scale), 1)
    theta = torch.zeros(features.size(1), dtype=torch.double)
    diag = torch.full_like(theta, ridge)
    diag[0] = 0
    for _ in range(50):
        p = (features @ theta).sigmoid()
        grad = features.T @ (p - labels) / len(labels) + theta * diag
        hessian = (features.T * (p * (1 - p))) @ features / len(labels) + torch.diag(diag)
        step = torch.linalg.solve(hessian, grad)
        if float(step.abs().max()) < 1.0e-10:
            break
        theta = theta - step / (features @ step).abs().max().div(4).clamp_min(1)
    assert torch.isfinite(theta).all()
    return Rule(method, mean.tolist(), scale.tolist(), theta[1:].tolist(), float(theta[0]))


def calibrate(rule, held, alpha=0.05):
    """Higher quantile of complete but wrong scores. Ties always abstain."""
    if not 0 < alpha < 1:
        raise ValueError("invalid target")
    negatives = held.info.complete & ~held.correct
    values = rule.probability(held.info)[negatives].sort().values
    k = math.ceil((len(values) + 1) * (1 - alpha))
    threshold = 1.0 if k > len(values) else float(values[k - 1])
    return replace(rule, threshold=threshold)

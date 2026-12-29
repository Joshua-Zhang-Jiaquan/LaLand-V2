"""Predictive quantities consume only committed-prefix features."""

from dataclasses import dataclass
import numpy as np
import torch

from chain_dev import mix
from chain_transfer import selector
from .counter import need

THETA = (0.0, -0.5, 0.5, -1.0, 1.0)
ARMS = ("native", "counts", "shuffle")
SLOTS = 4


def reassign(ids, values, rng):
    """One permutation of distinct retained IDs. Share it across duplicate lanes and slots."""
    out = np.zeros_like(values)
    for row, x, y in zip(ids, values, out, strict=True):
        original = {}
        for key, c in zip(row, x, strict=True):
            if key >= 0:
                need(original.setdefault(key, c) == c, "inconsistent count for a repeated ID")
            else:
                need(key == -1 and c == 0, "unexpected missing candidate")
        mapping = dict(zip(original, rng.permutation(list(original.values())), strict=True))
        y[:] = [mapping.get(t, 0) for t in row]
    return out


def tilt(weights, counts, theta, *, audit=False):
    """Reweight each page separately. Inputs use FP64, before the original roundoff fix."""
    need(
        weights.dtype == torch.float64
        and weights.shape == (len(counts), SLOTS, 32)
        and counts.shape == (len(weights), 32)
        and counts.dtype == torch.long
        and (counts >= 0).all()
        and theta in THETA
        and torch.isfinite(weights).all()
        and (weights >= 0).all(),
        "tilt inputs",
    )
    if theta == 0:
        return weights
    page = weights.unflatten(-1, (2, 16))
    raw = (1 + counts.double()).pow(theta).view(-1, 1, 2, 16) * page
    before = page.sum(-1, keepdim=True)
    after = raw.sum(-1, keepdim=True)
    rescaled = raw * (before / torch.where(after > 0, after, 1.0))
    need(
        torch.equal(rescaled > 0, page > 0)
        and torch.allclose(rescaled.sum(-1, keepdim=True), before, rtol=2e-14, atol=0),
        "page mass changed",
    )
    result = rescaled.flatten(2)
    if audit:
        from .scalar import tilt as reference

        for j in (0, len(counts) - 1):
            for k in range(SLOTS):
                target = reference(weights[j, k].tolist(), counts[j].tolist(), theta)
                np.testing.assert_allclose(result[j, k].numpy(), target, rtol=2e-14, atol=0)
    return result


def propose(ids, mass, fallback):
    """Compare the pooled FP32 weights to the unmodified fallback and reject distinct ties."""
    valid = ids >= 0
    same = (ids[:, :, None] == ids[:, None, :]) & valid[:, :, None]
    pooled = (mass.float() @ same.float()).masked_fill(~valid[:, None, :], -1)
    high, ix = pooled.max(-1)
    winner = ids.gather(1, ix)
    tie = ((pooled == high[..., None]) & (ids[:, None, :] != winner[..., None])).any(-1)
    return torch.where((high > fallback) & ~tie, winner, -1)


@dataclass
class Block:
    ids: torch.Tensor
    weights: torch.Tensor
    fallback: torch.Tensor
    active: torch.Tensor
    scale: torch.Tensor
    real: torch.Tensor
    control: torch.Tensor
    original: torch.Tensor
    features: torch.Tensor

    def arms(self, options, *, audit):
        result = {}
        for key, theta, shuffled in options:
            need(key not in result, "duplicate arm")
            mass = tilt(self.weights, self.control if shuffled else self.real, theta, audit=audit)
            result[key] = mass
        return result


def prepare(observations, reader, rng):
    items = [r.item() for r in observations]
    raw = mix.collect(items)
    chosen, _ = selector.apply(raw, reader.coef)
    prediction = reader.reader(chosen)
    original = prediction.top(chosen)[:, :SLOTS]
    weights = prediction.address[:, :SLOTS].double()
    ids = chosen.tokens.flatten(1)
    total = weights.sum(-1)
    scale = total.clamp_min(1.0)
    fallback = prediction.fallback[:, :SLOTS]
    need(
        mix.ACTIVE == SLOTS
        and mix.BETA == 0.5
        and prediction.address.dtype == torch.float32
        and not prediction.address[:, SLOTS:].count_nonzero()
        and not weights.masked_select((ids < 0)[:, None, :]).count_nonzero()
        and bool((total <= 1.000002).all())
        and torch.equal(original, propose(ids, weights, fallback)),
        "unexpected baseline or FP32 proposal",
    )
    external = np.stack([r.counts for r in observations]).reshape(len(ids), 32)
    visible = np.where(ids.numpy() >= 0, external, 0)
    shuffled = reassign(ids.numpy(), visible, rng)
    return Block(
        ids,
        weights,
        fallback,
        (weights / scale[..., None]).sum(-1),
        scale,
        torch.from_numpy(visible),
        torch.from_numpy(shuffled),
        original,
        selector.features(raw).long(),
    )

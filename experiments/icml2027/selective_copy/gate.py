"""Confidence estimates from a frozen prefix reader. No task or target inputs."""

from dataclasses import dataclass
from typing import NamedTuple

import torch

from chain_pointer.reader import Prediction, match
from pair_pointer.reader import alignment

ADDRESS = (
    "mass_logit",
    "min_token",
    "mean_token",
    "std_token",
    "fallback",
    "peak_slot",
    "page_focus",
)
PREFIX = (
    "strongest",
    "second",
    "common_run",
    "fragments",
    "both_query",
    "either_query",
    "query_repeat",
    "source_repeat",
    "cross_repeat",
    "visible_density",
    "leading_overlap",
)
METHODS = ("product", "platt", "address", "prefix", "joint")


class Evidence(NamedTuple):
    complete: torch.Tensor
    raw: torch.Tensor
    address: torch.Tensor
    prefix: torch.Tensor

    def table(self, method):
        if method == "platt":
            return self.address[:, :1]
        if method == "address":
            return self.address
        if method == "prefix":
            return self.prefix
        if method == "joint":
            return torch.cat((self.address, self.prefix), 1)
        raise ValueError("unknown features")


@torch.no_grad()
def observe(reader, pair):
    """Read once, then extract ID-invariant diagnostics of the same candidate."""
    if reader.training or any(p.requires_grad for p in reader.parameters()):
        raise ValueError("use the frozen paired reader")
    pred = reader(pair)
    filters = reader.source.emit
    slots = filters.amax(-1) > filters.amin(-1)
    winners = pred.top(pair)[:, slots]
    complete = (winners >= 0).all(-1)
    addr = pred.address[:, slots]
    ids = pair.tokens.flatten(1)
    valid = pair.valid.flatten(1)
    same = (winners[..., None] == ids[:, None, :]) & valid[:, None, :]
    confidence = (addr * same).sum(-1).double().clamp(0, 1)
    raw = confidence.prod(-1) * complete
    mass = torch.logit(raw.clamp(1.0e-8, 1 - 1.0e-8))

    def avg(x):
        return x.double().flatten(1).mean(-1)

    address = torch.stack(
        (
            mass,
            confidence.amin(-1),
            confidence.mean(-1),
            confidence.std(-1, unbiased=False),
            avg(pred.fallback[:, slots]),
            avg(addr.amax(-1)),
            avg(addr.unflatten(-1, (2, -1)).sum(-1).amax(-1)),
        ),
        -1,
    )

    equal = match(pair)
    source, visible = alignment(equal)
    strength = source.amax(-1)
    touched = equal.any(-2)
    width = pair.visible.size(-1)
    paths = reader.source.relative.flatten().expand(len(ids), 2, -1)
    counts = source.new_zeros((len(ids), 2, 2 * width - 1))
    counts.scatter_add_(2, paths, equal.flatten(2).float())
    fragments = counts.amax(-1) - strength
    repeats = (pair.visible[..., None] == pair.visible[:, None, :]) & (pair.visible[..., None] >= 0)
    copies = (pair.tokens[..., None] == pair.tokens.unsqueeze(-2)) & pair.valid[..., None]
    cross = (
        (pair.tokens[:, 0, :, None] == pair.tokens[:, 1, None, :])
        & pair.valid[:, 0, :, None]
        & pair.valid[:, 1, None, :]
    )
    # These features are invariant to names of tokens and to chronology units.
    prefix = torch.stack(
        (
            strength.amax(-1) / width,
            strength.amin(-1) / width,
            visible.amin(1).amax(-1) / width,
            fragments.amax(-1) / width,
            avg(touched.all(1)),
            avg(touched.any(1)),
            avg(repeats.triu(1)),
            avg(copies.triu(1)),
            avg(cross),
            avg(equal),
            avg(touched[:, 0]),
        ),
        1,
    ).double()
    return pred, winners, Evidence(complete, raw, address, prefix)


@dataclass(frozen=True)
class Rule:
    method: str
    mean: list
    scale: list
    coefficient: list
    intercept: float
    threshold: float = 1.0

    def probability(self, observation):
        if self.method == "product":
            return observation.raw
        x = observation.table(self.method)

        def vec(values):
            return x.new_tensor(values)

        logits = ((x - vec(self.mean)) / vec(self.scale)) @ vec(self.coefficient) + self.intercept
        return logits.sigmoid() * observation.complete

    def decide(self, observation):
        return observation.complete & (self.probability(observation) > self.threshold)


@torch.no_grad()
def apply(reader, rule, pair):
    """An accepted prediction is unchanged. A rejection returns all probability to fallback."""
    prediction, _, observations = observe(reader, pair)
    score = rule.probability(observations)
    keep = observations.complete & (score > rule.threshold)
    result = Prediction(prediction.address * keep[:, None, None])
    return result, score, keep

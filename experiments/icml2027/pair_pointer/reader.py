"""Independent direct alignments and output-conditioned transfer on one selected pair."""

import torch
from torch import nn
from torch.nn import functional as F
from chain_pointer.reader import Prediction, match, diagonal
from chain_pointer.receipts import synthetic_reader


def alignment(equal):
    """Best aligned run ending at each source and visible position independently."""
    last = torch.zeros_like(equal[..., 0, :], dtype=torch.float32)
    visible = last
    lengths = []
    for row in equal.unbind(-2):
        last = (F.pad(last[..., :-1], (1, 0)) + 1) * row
        visible = torch.maximum(visible, last)
        lengths.append(last.amax(-1))
    return torch.stack(lengths, -1), visible


def distribution(logits, valid):
    return logits.masked_fill(~valid, -1e8).softmax(-1) * valid


class Companion(nn.Module):
    """Counter interference using relative chronology, query agreement and alignment support."""

    def __init__(self):
        super().__init__()
        self.source = synthetic_reader()
        self.unique = nn.Parameter(torch.zeros(()))
        self.compare = nn.Parameter(torch.tensor([2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
        self.rank = nn.Parameter(torch.zeros(4))
        self.age = nn.Parameter(torch.zeros(4))
        self.transfer = nn.Parameter(torch.tensor([0.0, 1.0, 0.0]))
        self.confidence = nn.Parameter(torch.tensor([-2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))

    def primary(self, pair, emit, no_age, no_rank, no_unique):
        valid = pair.valid
        eq = match(pair)
        lengths, end = alignment(eq)
        base = self.source
        uncommon = (~eq.flip(1).any(-2)).float()
        unique = diagonal(eq, uncommon)
        if no_unique:
            unique = torch.zeros_like(unique)
        degree = F.softplus(base.scale)
        direct = distribution(degree * lengths + self.unique * unique, valid)
        strength = lengths.amax(-1)
        support = (strength > 0) * base.accept(strength[..., None]).squeeze(-1).sigmoid()
        # The sum of the trained emission kernels predicts which already-loaded
        # tokens a direct read could copy. No output token is observed here.
        exposure = (direct @ emit.sum(0)) * valid
        count = exposure.sum(-1)
        probability = (degree * end).softmax(-1)
        agreement = (probability[:, 0] * probability[:, 1]).sum(-1)
        gap = strength[:, 0] - strength[:, 1]
        same = (gap == 0).float() * agreement
        touched = eq.any(-2).float()
        overlap = touched.prod(1).sum(-1) / touched.amax(1).sum(-1).clamp_min(1)
        features = torch.stack((torch.ones_like(same), agreement, same, overlap), -1)
        # A rival matching most of a diagonal with an internal break differs
        # from two independently complete records embedded in a longer prompt.
        slots = base.relative.flatten().expand(len(eq), 2, -1)
        sums = strength.new_zeros((len(eq), 2, int(2 * eq.size(-1) - 1)))
        sums.scatter_add_(2, slots, eq.flatten(2).float())
        fragments = sums.amax(-1) - strength
        advantage = (strength - strength.flip(1)).clamp(-1, 1)
        evidence = torch.stack(
            (
                strength,
                strength.sign(),
                strength * agreement[:, None],
                unique.amax(-1),
                count,
                support,
                unique.amax(-1) * agreement[:, None],
                fragments,
                advantage,
            ),
            -1,
        )
        delta = (evidence[:, 0] - evidence[:, 1]) @ self.compare
        if not no_rank:
            delta = delta + features @ self.rank
        if not no_age:
            sign = (pair.positions[:, 0] - pair.positions[:, 1]).sign().float()
            delta = delta + sign * (features @ self.age)
        prob = distribution(torch.stack((delta, torch.zeros_like(delta)), -1), valid.any(-1))
        return direct, prob, support, exposure, eq, agreement

    def secondary(self, pair, direct, exposure, eq, no_projection, emit, support, agreement):
        base = self.source
        valid = pair.valid
        cross = (
            (pair.tokens[:, 0, :, None] == pair.tokens[:, 1, None, :])
            & valid[:, 0, :, None]
            & valid[:, 1, None, :]
        )
        cross = torch.stack((cross, cross.transpose(-1, -2)), 1)
        smooth = direct @ base.transfer.sigmoid()[base.relative]
        broad = diagonal(cross, smooth.flip(1))
        mass = exposure.sum(-1).flip(1)
        if no_projection:
            exposure = torch.zeros_like(exposure)
        predicted = diagonal(cross, exposure.flip(1))
        novel = diagonal(cross, (exposure * (~eq.any(-1))).flip(1))
        # Relative overlaps run in the opposite direction from the incoming
        # primary distribution. Each root can use only the other loaded page.
        coeff = torch.stack((broad, predicted, novel), -1)
        score = F.softplus(base.relay_scale) * broad + coeff @ self.transfer
        second = distribution(score, valid)
        prior = coeff.amax(-2)
        proof = prior[..., 1]
        delivered = ((second @ emit.sum(0)) * valid).sum(-1)
        deficit = delivered - mass
        extra = torch.stack((deficit, support, agreement[:, None] * support), -1)
        evidence = torch.cat(
            (
                torch.ones_like(proof[..., None]),
                prior,
                (proof - mass)[..., None],
                (proof / mass.clamp_min(1))[..., None],
                extra,
            ),
            -1,
        )
        gate = (evidence @ self.confidence).sigmoid() * (broad.amax(-1) > 0)
        return second, gate.flip(1)

    def forward(
        self,
        pair,
        *,
        no_age=False,
        no_rank=False,
        no_relay=False,
        no_unique=False,
        no_projection=False,
    ):
        base = self.source
        visible = base.emit.amax(-1) > base.emit.amin(-1)
        emit = base.emit.softmax(-1)[:, base.relative] * visible[:, None, None]
        direct, prob, support, exposure, eq, agreement = self.primary(
            pair, emit, no_age, no_rank, no_unique
        )
        scale = prob * support
        if no_relay:
            mixture = scale[..., None] * direct
        else:
            second, gate = self.secondary(
                pair, direct, exposure, eq, no_projection, emit, support, agreement
            )
            mixture = (scale * (1 - gate))[..., None] * direct + (scale * gate).flip(1)[
                ..., None
            ] * second
        address = torch.einsum("bpi,tij->btpj", mixture, emit)
        return Prediction((address * pair.valid[:, None]).flatten(2))

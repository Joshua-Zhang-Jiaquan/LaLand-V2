"""Learned addressing with a single prefix read and optional soft within-pair transfer."""

from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F


N = 16
SLOTS = 32


class Pair(NamedTuple):
    visible: torch.Tensor
    tokens: torch.Tensor
    positions: torch.Tensor

    def reverse(self):
        return Pair(self.visible, self.tokens.flip(1), self.positions.flip(1))

    def newer(self):
        return (self.positions > self.positions.flip(1)).long()

    @property
    def valid(self):
        return (self.tokens >= 0) & (self.positions >= 0).unsqueeze(-1)


def read_prefix(prefix, selected):
    """Fence at the committed block boundary. Gather exactly the selected pair once."""
    if prefix.ndim != 2 or prefix.size(1) % 32 or selected.shape != (len(prefix), 2):
        raise ValueError("use clean [B,32*n] prefixes and [B,2] historical positions")
    if prefix.dtype != torch.long or selected.dtype != torch.long:
        raise ValueError("clean nonnegative token IDs and integer positions required")
    n = prefix.size(1) // N
    if ((selected != -1) & ((selected < 0) | (selected >= n - 1))).any():
        raise ValueError("both selected pages must precede recency")
    if ((selected[:, 0] >= 0) & (selected[:, 0] == selected[:, 1])).any():
        raise ValueError("duplicate historical page")
    if not n:
        visible = prefix.new_full((len(prefix), N), -1)
        return Pair(visible, visible[:, None].expand(-1, 2, -1), selected)
    safe = torch.where(selected >= 0, selected, n - 1)
    ids = prefix.reshape(len(prefix), n, N).gather(1, safe[..., None].expand(-1, -1, N))
    visible = prefix[:, -N:]
    if (visible < 0).any() or (ids < 0).any():
        raise ValueError("visible prefix pages must contain nonnegative IDs")
    return Pair(visible, ids.masked_fill(selected[..., None] < 0, -1), selected)


class Prediction(NamedTuple):
    """Unconditional mass per address. The remainder returns to the vocabulary branch."""

    address: torch.Tensor

    @property
    def fallback(self):
        return (1 - self.address.sum(-1)).clamp_min(0)

    @torch.no_grad()
    def top(self, pair):
        ids = pair.tokens.flatten(1)
        valid = pair.valid.flatten(1)
        same = (ids.unsqueeze(-1) == ids.unsqueeze(-2)) & valid.unsqueeze(-1)
        pooled = self.address @ same.to(self.address.dtype)
        pooled = pooled.masked_fill(~valid[:, None], -1.0)
        high = pooled.amax(-1)
        winners = pooled == high.unsqueeze(-1)
        # Abstain on ties between different IDs to preserve relabeling symmetry.
        winner = torch.where(winners, ids[:, None], torch.iinfo(ids.dtype).max).amin(-1)
        ambiguous = (winners & (ids[:, None] != winner[..., None])).any(-1)
        return torch.where((high > self.fallback) & ~ambiguous, winner, -1)


def match(pair):
    return (pair.tokens[..., None] == pair.visible[:, None, None, :]) & pair.valid[..., None]


def diagonal(equal, weights):
    """Longest matching suffix at each source token, with weighted matched evidence.

    A match at (i,j) extends only the path ending at (i-1,j-1). Soft weights
    live on the other sequence. No boundary position or key span is provided.
    """
    prev = torch.zeros_like(weights)
    row = []
    for active in equal.unbind(-2):
        prev = (weights + F.pad(prev[..., :-1], (1, 0))) * active
        row.append(prev.amax(-1))
    return torch.stack(row, -1)


def normalize(logits, valid):
    masked = logits.masked_fill(~valid, -1e8)
    return (masked.flatten(1).softmax(-1).view_as(masked)) * valid


class Relay(nn.Module):
    """One or two alignment passes on an immutable pair. No embedding table."""

    def __init__(self, *, second=True, age=True, monotone=False, fragments=False):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(()))
        self.age = nn.Parameter(torch.zeros(())) if age else None
        self.fragment = nn.Parameter(torch.zeros(())) if fragments else None
        self.monotone = monotone
        shape = (2 * N - 1,) if monotone else (SLOTS, 2 * N - 1)
        self.emit = nn.Parameter(torch.zeros(*shape))
        self.accept = nn.Linear(1, 1)
        nn.init.ones_(self.accept.weight)
        nn.init.zeros_(self.accept.bias)
        self.second = second
        if second:
            self.transfer = nn.Parameter(torch.zeros(2 * N - 1))
            self.relay_scale = nn.Parameter(torch.zeros(()))
            self.combine = nn.Linear(1, 1)
            nn.init.ones_(self.combine.weight)
            nn.init.zeros_(self.combine.bias)
        # Only *relative* geometry. The learned emit kernel moves a distribution
        # over possible alignment sites to a distribution over copied stream starts.
        index = torch.arange(N)
        delta = index[None] - index[:, None]
        self.register_buffer("relative", delta + N - 1, persistent=False)
        if self.monotone:
            shift = delta.unsqueeze(0) - torch.arange(SLOTS)[:, None, None] + N - 1
            self.register_buffer(
                "projection", torch.where(shift < 0, 2 * N - 1, shift), persistent=False
            )

    def anchors(self, pair, *, no_age=False, no_relay=False):
        valid = pair.valid
        equal = match(pair)
        observed = diagonal(equal, torch.ones_like(pair.tokens, dtype=self.emit.dtype))
        score = observed * F.softplus(self.scale)
        if self.age is not None and not no_age:
            score = score + self.age * pair.newer().unsqueeze(-1)
        direct = normalize(score, valid)
        peak = observed.amax((1, 2))
        confidence = self.accept(peak[:, None]).squeeze(-1)
        if self.fragment is not None:
            # Additional matches on a broken diagonal beyond the strongest
            # contiguous match. The learned coefficient may suppress a copy.
            total = observed.new_zeros((*peak.shape, 2, 2 * N - 1))
            ids = self.relative.flatten().expand(len(peak), 2, -1)
            total.scatter_add_(2, ids, equal.flatten(2).to(observed.dtype))
            confidence = confidence + self.fragment * (total.amax((1, 2)) - peak)
        support = (peak > 0) * confidence.sigmoid()
        if not self.second or no_relay:
            return direct, support
        # The first endpoint distribution transports learned exposure to nearby
        # content. The other page can match only IDs retained in this same pair.
        exposure = direct @ self.transfer.sigmoid()[self.relative]
        one = pair.tokens[:, 0, :, None] == pair.tokens[:, 1, None, :]
        one = one & valid[:, 0, :, None] & valid[:, 1, None, :]
        cross = torch.stack((one, one.transpose(-1, -2)), 1)
        linked = diagonal(cross, exposure.flip(1))
        posterior = normalize(F.softplus(self.relay_scale) * linked, valid)
        strength = linked.amax((1, 2))
        mix = self.combine(strength[:, None]).sigmoid()
        anchor = torch.lerp(direct, posterior, mix[..., None])
        return anchor, support

    def forward(self, pair, *, no_age=False, no_relay=False):
        anchor, support = self.anchors(pair, no_age=no_age, no_relay=no_relay)
        # Relative address kernels have no fixed key length, start or lag.
        # A separate ablation assumes contiguous emission in destination order.
        if self.monotone:
            emit = F.pad(self.emit.softmax(0), (0, 1))[self.projection]
        else:
            emit = self.emit.softmax(-1)[:, self.relative]
            if not self.training:
                # Exactly flat, untrained filters supply no address information.
                informed = self.emit.amax(-1) > self.emit.amin(-1)
                emit = emit * informed[:, None, None]
        address = torch.einsum("bpi,tij->btpj", anchor, emit)
        address = address * pair.valid[:, None] * support[:, None, None, None]
        return Prediction(address.flatten(2))


class RetunedContent(nn.Module):
    """The prior visible-channel convolution with learned recency and abstention."""

    def __init__(self):
        super().__init__()
        self.kernel = nn.Parameter(torch.zeros(SLOTS, N, N))
        self.age = nn.Parameter(torch.zeros(()))
        self.accept = nn.Linear(1, 1)
        nn.init.ones_(self.accept.weight)
        nn.init.zeros_(self.accept.bias)

    def forward(self, pair):
        eq = match(pair).transpose(-1, -2)
        raw = F.conv1d(F.pad(eq.flatten(0, 1).to(self.kernel.dtype), (N - 1, 0)), self.kernel)
        raw = raw.reshape(-1, 2, SLOTS, N).transpose(1, 2)
        mask = pair.valid
        peak = raw.masked_fill(~mask[:, None], 0.0).amax((-1, -2))
        active = mask.flatten(1).any(-1)
        support = self.accept(peak[..., None]).squeeze(-1).sigmoid() * active[:, None]
        raw = raw + self.age * pair.newer()[:, None, :, None]
        prob = raw.masked_fill(~mask[:, None], -1e8).flatten(2).softmax(-1)
        if not self.training:
            filters = self.kernel.flatten(1)
            support = support * (filters.amax(-1) > filters.amin(-1))
        return Prediction(support[..., None] * prob)


def likelihood(pred, pair, gold):
    """Sum mass over equivalent token addresses. Targets are used only after reading."""
    mass = pred.address[:, : gold.size(1)]
    ids = pair.tokens.flatten(1)
    eligible = (ids[:, None, :] == gold[..., None]) & pair.valid.flatten(1)[:, None]
    copied = (mass * eligible).sum(-1)
    return torch.where(gold < 0, pred.fallback[:, : gold.size(1)], copied)

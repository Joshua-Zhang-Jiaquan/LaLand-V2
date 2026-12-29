"""Learned vocabulary/pointer mixture over the two selected historical pages."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

import model as block


class CopyRead(NamedTuple):
    ids: torch.Tensor
    keys: torch.Tensor
    valid: torch.Tensor


class Terms(NamedTuple):
    pointer: torch.Tensor
    log_keep: torch.Tensor
    log_copy: torch.Tensor


class CopyHead(nn.Module):
    """Address prefix tokens with a learned position-aware query. No answer labels."""

    def __init__(self, c):
        super().__init__()
        d = c.copy_dim
        self.q = block.linear(c.d_model, d)
        self.k = block.linear(c.kv_heads * c.dh, d)
        self.slot = nn.Parameter(torch.empty(32, d))
        self.source = nn.Parameter(torch.empty(32, d))
        self.relative = nn.Parameter(torch.zeros(32, 32))
        self.gate = nn.Linear(c.d_model, 1)
        self.gate_slot = nn.Parameter(torch.zeros(32))
        for w in (self.q.weight, self.k.weight):
            nn.init.normal_(w, std=0.02)
        for w in (self.slot, self.source):
            nn.init.normal_(w, std=0.125)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, math.log(1 / 99))

    def prepare(self, archive, chosen, values, valid, shuffle):
        """Project the unperturbed address once. Value shuffling moves IDs with V."""
        if archive is None:
            ids = chosen.new_zeros((*chosen.shape, 16))
        else:
            ids = archive.fetch(chosen).long()
        if shuffle:
            ids = ids.roll(7, -1)
        values = values[:, :, :, 16:].transpose(2, 3).flatten(3)
        keys = self.k(values).float() + self.source.float()
        return CopyRead(ids.flatten(2), keys, valid[:, :, 16:])

    def terms(self, h, read):
        # keys are fixed for every reveal, the query depends on the current decoder hidden.
        q = self.q(h).float() + self.slot.float()
        gate = self.gate(h).squeeze(-1).float() + self.gate_slot.float()
        with block.fp32(q):
            raw = (q @ read.keys.float().transpose(-1, -2)) / math.sqrt(q.size(-1))
            raw = raw + self.relative.float()
            support = read.valid.unsqueeze(2)
            # Finite masked logits avoid a softmax over all negative infinity.
            pointer = F.log_softmax(raw.masked_fill(~support, -1e30), -1)
            available = read.valid.any(-1, keepdim=True)
            log_keep = torch.where(available, F.logsigmoid(-gate), 0.0)
            log_copy = torch.where(available, F.logsigmoid(gate), -torch.inf)
        return Terms(pointer, log_keep, log_copy)

    def loss(self, h, read, y, vocab_nll):
        """Only score the target. No batch × slots × vocabulary pointer tensor."""
        terms = self.terms(h, read)
        match = (read.ids.unsqueeze(2) == y[..., None]) & read.valid.unsqueeze(2)
        match_log = torch.logsumexp(terms.pointer.masked_fill(~match, -1e30), -1)
        return -torch.logaddexp(terms.log_keep - vocab_nll, terms.log_copy + match_log)

    def combine(self, logits, h, read, selection):
        """Scores for selected target slots, summing all occurrences of a source ID."""
        terms = self.terms(h, read)
        log_vocab = F.log_softmax(logits.float(), -1)
        base = log_vocab + terms.log_keep[selection][..., None]
        pointer = terms.pointer[selection]
        indices = read.ids.unsqueeze(2).expand_as(terms.pointer)[selection]
        support = read.valid.unsqueeze(2).expand_as(terms.pointer)[selection]
        # Group duplicate source IDs on a 32 × 32 support, then apply exactly
        # one nonzero correction per unique vocabulary entry. Invalid padding
        # may share index zero with a legitimate token.
        same = (indices.unsqueeze(-1) == indices.unsqueeze(-2)) & support.unsqueeze(-2)
        grouped = torch.logsumexp(pointer.unsqueeze(-2).masked_fill(~same, -1e30), -1)
        seen = same.tril(-1).any(-1)
        leader = support & ~seen
        original = base.gather(-1, indices)
        updated = torch.logaddexp(original, terms.log_copy[selection][..., None] + grouped)
        delta = torch.where(leader, updated - original, 0.0)
        return base.scatter_add(-1, indices, delta)

"""Bounded prior-page retrieval with stable chronological tie breaking."""

import torch
from torch import nn

from .muir import linear


def select_pages(q, keys, available, capacity, k, tile=128):
    # Discovery needs no graph. Recompute only the selected scores for the backward pass.
    b, a, _ = q.shape
    with torch.no_grad(), torch.autocast(q.device.type, enabled=False):
        scores = q.new_empty((b, a, 0), dtype=torch.float32)
        chosen = scores.long()
        for start in range(0, keys.size(1), tile):
            key = keys[:, start : start + tile].float()
            s = q.float() @ key.transpose(-1, -2)
            idx = torch.arange(start, start + key.size(1), device=q.device)
            valid = (idx < available[:, None]) & (idx >= available[:, None] - capacity)
            scores = torch.cat([scores, s.masked_fill(~valid, -torch.inf)], -1)
            chosen = torch.cat([chosen, idx.expand(b, a, -1)], -1)
            order = scores.argsort(dim=-1, descending=True, stable=True)[..., :k]
            scores = scores.gather(-1, order)
            chosen = chosen.gather(-1, order)
        return chosen.masked_fill(~scores.isfinite(), -1)


class Archive(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, h, m = c["low"][0], c["high"][0], c["memory"]
        self.q = linear(d, m)
        self.k = linear(d, m)
        self.v = linear(d, m)
        self.out = linear(m, h)
        self.page, self.capacity, self.topk = c["page"], c["capacity"], c["topk"]

    def forward(self, x, state):
        b, n, d = x.shape
        p = self.page
        prev = 0 if state.keys is None else state.keys.size(1)
        pending = state.pending_count
        raw = x.float() if not pending else torch.cat((state.pending, x.float()), 1)
        count = raw.size(1) // p
        state.pending = raw[:, count * p :].clone()
        state.pending_count = raw.size(1) % p
        pooled = raw[:, : count * p].reshape(b, count, p, d).mean(2)
        keys, values = self.k(pooled), self.v(pooled)
        if prev:
            keys = torch.cat((state.keys, keys), 1)
            values = torch.cat((state.values, values), 1)
        q = self.q(x)
        available = prev + (torch.arange(n, device=x.device) + pending) // p
        result = []
        picks = []
        for start in range(0, n, 128):
            a = q[:, start : start + 128]
            ids = select_pages(a, keys, available[start : start + 128], self.capacity, self.topk)
            picks.append(ids)
            batch = torch.arange(b, device=x.device)[:, None, None]
            k, v = (t[batch, ids.clamp_min(0)] for t in (keys, values))
            scores = (a.float().unsqueeze(2) * k.float()).sum(-1) * a.size(-1) ** -0.5
            scores = scores.masked_fill(ids < 0, -torch.inf)
            probs = (
                scores.masked_fill((ids < 0).all(-1, keepdim=True), 0)
                .softmax(-1)
                .masked_fill(ids < 0, 0)
            )
            result.append((v * probs.unsqueeze(-1)).sum(-2))
        state.keys = keys[:, -self.capacity :].clone()
        state.values = values[:, -self.capacity :].clone()
        state.selected = torch.cat(picks, 1)
        base = state.anchors // p - prev
        state.selected = torch.where(state.selected < 0, -1, state.selected + base)
        return self.out(torch.cat(result, 1))

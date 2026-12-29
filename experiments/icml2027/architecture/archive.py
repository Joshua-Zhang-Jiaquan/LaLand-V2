"""Persistent page chunks and a bounded-probe, prefix-only angular hash index."""

from typing import NamedTuple

import torch
from torch.nn import functional as F

from model import fp32, gather


class Pages(NamedTuple):
    """Functional archive. Merge by doubling instead of copying the whole prefix on every append."""

    chunks: tuple
    start: int = 0

    def size(self, dim):
        if dim == 1:
            return self.start + sum(x.size(1) for x in self.chunks)
        return self.chunks[0].size(dim)

    @staticmethod
    def append(past, x):
        chunks = [] if past is None else list(past.chunks)
        start = 0 if past is None else past.start
        while chunks and chunks[-1].size(1).bit_length() <= x.size(1).bit_length():
            x = torch.cat([chunks.pop(), x], 1)
        return Pages(tuple(chunks) + (x,), start)

    def tail(self, n):
        length = self.size(1)
        if length - self.start <= n:
            return self
        pieces = []
        remaining = n
        for x in reversed(self.chunks):
            pieces.append(x[:, -remaining:].clone() if x.size(1) > remaining else x)
            remaining -= x.size(1)
            if remaining <= 0:
                break
        return Pages(tuple(reversed(pieces)), length - n)

    def dense(self):
        if self.start:
            raise ValueError("evicted archive has no dense prefix")
        return self.chunks[0] if len(self.chunks) == 1 else torch.cat(self.chunks, 1)

    def fetch(self, ids):
        """ids are [batch, blocks, slots]. Invalid, padded and evicted indices return zeros."""
        original = ids.device
        ids = ids.to(self.chunks[0].device)
        offset = self.start
        output = None
        for x in self.chunks:
            local = ids - offset
            ok = (local >= 0) & (local < x.size(1))
            values = gather(x, local.clamp(0, x.size(1) - 1))
            cond = ok.view(*ok.shape, *([1] * (x.ndim - 2)))
            output = torch.where(cond, values, 0.0 if output is None else output)
            offset += x.size(1)
        return output.to(original)

    def token_read(self, ids):
        return self.fetch(ids).transpose(2, 3).flatten(3, 4)


def projections(dim, seed, device):
    # Local RNG leaves shared model initialization unchanged.
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(dim, 48, generator=g, device="cpu", dtype=torch.float32)
    return F.normalize(x, dim=0).to(device)


def hashes(x, projection):
    with fp32(x):
        signs = (x.float() @ projection.float()).view(*x.shape[:-1], 4, 12) >= 0
        bits = 1 << torch.arange(12, device=x.device)
        return (signs.long() * bits).sum(-1).transpose(1, 2).contiguous()


@torch.no_grad()
def lookup(new_codes, q_codes, pos, offset, prior=None):
    """Commit only new pages and return the 16 newest admissible matches in each table.

    During parallel training a block can query strictly before the prior page. That page
    is reserved for automatic recency. Retain 17 IDs so excluding it is shard invariant.
    """
    b, tables, n = new_codes.shape
    dev = new_codes.device
    if prior is None:
        prior = torch.full((b, tables, 4096, 17), -1, dtype=torch.int32, device=dev)
    end = offset + n
    stride = end + 2
    numbers = offset + torch.arange(n, device=dev)
    packed = (new_codes.long() * stride + numbers).sort(-1).values

    def select(codes, bound, width):
        table_ids = codes[..., None].expand(-1, -1, -1, 17)
        previous = prior.gather(2, table_ids).long()
        limit = codes * stride + bound
        idx = torch.searchsorted(packed, limit.contiguous())
        indices = idx[..., None] - 1 - torch.arange(17, device=dev)
        values = packed.gather(-1, indices.clamp_min(0).flatten(-2)).view_as(indices)
        observed = torch.where(
            (indices >= 0) & (values // stride == codes[..., None]), values % stride, -1
        )
        previous = previous.masked_fill(previous >= bound[..., None], -1)
        return torch.cat((previous, observed), -1).topk(width, dim=-1).values

    # Repeated bucket IDs all write exactly the same sorted result.
    update = select(new_codes, torch.tensor(end, device=dev), 17)
    carry = prior.scatter(2, new_codes[..., None].expand_as(update), update.to(torch.int32))
    if q_codes is None:
        return None, carry
    ids = select(q_codes, (pos - 1)[None, None, :], 16)
    return deduplicate(ids, pos), carry


@torch.no_grad()
def query_index(codes, pos, prior):
    b, tables, n = codes.shape
    if prior is None:
        ids = codes.new_full((b, tables, n, 16), -1)
    else:
        ids = prior.gather(2, codes[..., None].expand(-1, -1, -1, 17)).long()
        ids = ids.masked_fill(ids >= (pos - 1)[None, None, :, None], -1).topk(16, -1).values
    return deduplicate(ids, pos)


def deduplicate(ids, pos):
    b = ids.size(0)
    ids = ids.transpose(1, 2).flatten(2).sort(-1, descending=True).values
    ids = ids.masked_fill(F.pad(ids[..., 1:] == ids[..., :-1], (1, 0)), -1)
    # If the hash neighborhood is sparse, use the two immediately preceding
    # admissible pages. Fill only empty slots, never exceed the lookup budget.
    for lag in (2, 3):
        recent = (pos - lag)[None, :, None].expand(b, -1, -1).clamp_min(-1)
        empty = ids < 0
        need = (ids >= 0).sum(-1, keepdim=True) < 2
        fill = (
            need & (~(ids == recent).any(-1, keepdim=True)) & empty & (empty.long().cumsum(-1) == 1)
        )
        ids = torch.where(fill, recent, ids)
    return ids.sort(-1).values


@torch.no_grad()
def shortlist(q, pages, ids):
    """Rank a bounded set of detached candidates, with ties broken by earlier positions."""
    raw = pages.fetch(ids)
    with fp32(q):
        score = (q.unsqueeze(-2) * raw).sum(-1).masked_fill(ids < 0, -torch.inf)
    order = score.argsort(dim=-1, descending=True, stable=True)[..., :16]
    result = ids.gather(-1, order)
    return F.pad(result, (0, 16 - result.size(-1)), value=-1)


def regions(ids):
    """Report unique 128-token regions induced by fine ranking for non-hierarchical routes."""
    region = ids // 8
    rank = torch.arange(region.size(-1), device=ids.device)
    repeated = ((region[..., None] == region.unsqueeze(-2)) & (rank[None, :] < rank[:, None])).any(
        -1
    )
    keep = (region >= 0) & (~repeated)
    order = rank.expand_as(region).masked_fill(~keep, region.size(-1)).sort(-1).values[..., :4]
    return region.gather(-1, order.clamp_max(region.size(-1) - 1)).masked_fill(
        order >= region.size(-1), -1
    )

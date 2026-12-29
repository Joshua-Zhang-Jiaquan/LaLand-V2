"""Persistent bounded lexical event buffer for serial, aligned CPU inference."""

from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from architecture import lexical


PERIOD = 32
POSTINGS = lexical.INDEX_SHAPE[0]
STRIDE = lexical.MAX_PAGES
SENTINEL = POSTINGS * STRIDE
EVENTS = 2 * lexical.EVENTS
TABLE_BYTES = POSTINGS * 3 * 4


def _validate_batch(b):
    if type(b) is not int or b < 1:
        raise ValueError("positive integer batch required")


def _advance(delta, ids, offset):
    # One (bucket,page) record, even if tokens or adjacent pair hashes repeat.
    pages = torch.arange(offset, offset + 2, dtype=torch.long)
    keys = lexical._buckets(ids) * STRIDE + pages[None, :, None]
    ordered = keys.flatten(1).sort(-1).values
    dup = F.pad(ordered[:, 1:] == ordered[:, :-1], (1, 0))
    latest = ordered.masked_fill(dup, SENTINEL)
    return torch.cat((delta, latest), dim=1).sort(-1).values


def _rows(base, delta, codes):
    """Get newest three distinct page IDs per bucket. Sorted padding is never valid."""
    if base is None:
        old = codes.new_full((*codes.shape, 3), -1, dtype=torch.int32)
    else:
        old = base.gather(1, codes[..., None].expand(-1, -1, 3))
    return _merge_rows(old, delta, codes)


def _merge_rows(old, delta, codes):
    if delta.size(1) == 0:
        return old
    end = torch.searchsorted(delta, (codes + 1) * STRIDE)
    index = end[..., None] - torch.arange(1, 4)
    raw = delta.gather(1, index.clamp_min(0).flatten(1)).reshape_as(index)
    valid = (index >= 0) & (raw // STRIDE == codes[..., None])
    recent = (raw % STRIDE).masked_fill(~valid, -1).to(torch.int32)
    # Every buffered page is newer than, and disjoint from, the immutable base.
    return torch.cat((old, recent), dim=-1).topk(3, -1).values


def _offer(base, codes, values, width=POSTINGS):
    indices = codes[..., None].expand_as(values)
    if base is None:
        fresh = codes.new_full((len(codes), width, 3), -1, dtype=torch.int32)
        # Only a newly allocated output is filled. Never mutate an input or an old snapshot.
        return fresh.scatter_reduce_(1, indices, values, reduce="amax")
    return base.scatter_reduce(1, indices, values, reduce="amax")


def _compact_search(base, delta):
    """Slow reference retained to isolate the cost of redundant compaction searches."""
    if delta.size(1) == 0 and base is not None:
        return base
    codes = (delta // STRIDE).masked_fill(delta == SENTINEL, 0)
    return _offer(base, codes, _rows(base, delta, codes))


def _compact(base, delta, width=POSTINGS):
    if delta.size(1) == 0 and base is not None:
        return base
    # For each sorted distinct event, compute its predecessor triple directly.
    # Every coordinate grows monotonically across same-bucket writer offers.
    # Out-of-range sentinels offer [-1,-1,-1] to bucket 0 and cannot alter it.
    valid = delta != SENTINEL
    raw = delta // STRIDE
    codes = raw.masked_fill(~valid, 0)
    if base is None:
        first = second = codes.new_full(codes.shape, -1, dtype=torch.int32)
    else:
        first, second = base.gather(1, codes[..., None].expand(-1, -1, 2)).unbind(-1)
    padded = F.pad(raw, (2, 0), value=-1)
    pages = F.pad((delta % STRIDE).to(torch.int32), (2, 0))
    one = padded[:, 1:-1] == raw
    two = padded[:, :-2] == raw
    prev = torch.where(one, pages[:, 1:-1], first)
    before = torch.where(two, pages[:, :-2], torch.where(one, first, second))
    values = torch.stack((pages[:, 2:], prev, before), -1).masked_fill(~valid[..., None], -1)
    return _offer(base, codes, values, width)


@dataclass(frozen=True, eq=False, slots=True)
class Snapshot:
    """Use empty() or import_dense() for construction. Public calls never return owned storage."""

    pages: int
    _base: torch.Tensor | None = field(repr=False)
    _delta: torch.Tensor = field(repr=False)

    @classmethod
    def empty(cls, batch):
        _validate_batch(batch)
        return cls(0, None, torch.empty((batch, 0), dtype=torch.long, device="cpu"))

    @classmethod
    def import_dense(cls, base, pages):
        """Take one defensive copy of a trusted original index at the stated cut."""
        if (
            type(pages) is not int
            or pages % 2
            or not 2 <= pages <= STRIDE
            or not base.is_cpu
            or base.dtype != torch.int32
            or base.ndim != 3
            or base.shape[1:] != lexical.INDEX_SHAPE
            or not len(base)
        ):
            raise ValueError("invalid dense prefix")
        return cls(pages, base.clone(), base.new_empty((len(base), 0), dtype=torch.long))

    @property
    def batch(self):
        return len(self._delta)

    @property
    def buffered(self):
        return self._delta.shape[1] // EVENTS

    @property
    def resident(self):
        return self.batch * TABLE_BYTES * (self._base is not None) + 8 * self._delta.numel()

    def _borrow(self):
        """Internal read-only argument for the frozen functional multi-block fallback."""
        return _compact(self._base, self._delta)

    def dense(self):
        """Export a materialized copy independent of all current and previous states."""
        result = self._borrow()
        return result.clone() if result is self._base else result

    def read(self, codes):
        if (
            not codes.is_cpu
            or codes.dtype != torch.long
            or codes.ndim != 2
            or len(codes) != self.batch
            or not ((codes >= 0) & (codes < POSTINGS)).all()
        ):
            raise ValueError("invalid bucket matrix")
        return _rows(self._base, self._delta, codes)

    def append(self, ids, *, text_vocab=lexical.BUCKETS):
        if (
            not ids.is_cpu
            or ids.dtype != torch.int32
            or ids.shape != (self.batch, 2, 16)
            or self.pages + 2 > STRIDE
            or type(text_vocab) is not int
            or not 0 < text_vocab <= lexical.BUCKETS
            or not ((ids >= 0) & (ids < text_vocab)).all()
        ):
            raise ValueError("two in-range CPU int32 pages required")
        events = _advance(self._delta, ids, self.pages)
        if events.size(1) == PERIOD * EVENTS:
            dense = _compact(self._base, events)
            return Snapshot(self.pages + 2, dense, events.new_empty((self.batch, 0)))
        return Snapshot(self.pages + 2, self._base, events)

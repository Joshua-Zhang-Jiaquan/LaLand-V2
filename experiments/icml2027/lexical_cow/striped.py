"""Staggered compaction. A decode step rewrites at most one of four independent base tensors."""

from dataclasses import dataclass, field

import torch

from architecture import lexical
from .index import (
    PERIOD,
    POSTINGS,
    STRIDE,
    SENTINEL,
    EVENTS,
    TABLE_BYTES,
    _advance,
    _compact,
    _merge_rows,
    _validate_batch,
)

PARTS = 4
WIDTH = POSTINGS // PARTS
STEP = PERIOD // PARTS
KEEP = (PERIOD - STEP) * EVENTS


@dataclass(frozen=True, eq=False, slots=True)
class Striped:
    pages: int
    _parts: tuple = field(repr=False)
    _delta: torch.Tensor = field(repr=False)
    phase: int = 0

    @classmethod
    def empty(cls, batch):
        _validate_batch(batch)
        return cls(0, (None,) * PARTS, torch.empty((batch, 0), dtype=torch.long, device="cpu"))

    @classmethod
    def import_dense(cls, base, pages):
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
        # Independent storage allows individual old stripes to die after a single update.
        parts = tuple(x.clone(memory_format=torch.contiguous_format) for x in base.split(WIDTH, 1))
        return cls(pages, parts, base.new_empty((len(base), 0), dtype=torch.long))

    @property
    def batch(self):
        return len(self._delta)

    @property
    def buffered(self):
        return self._delta.shape[1] // EVENTS

    @property
    def resident(self):
        count = sum(x is not None for x in self._parts)
        return self.batch * TABLE_BYTES // PARTS * count + 8 * self._delta.numel()

    def _borrow(self):
        return self.dense()

    def dense(self):
        parts = [
            (
                t
                if t is not None
                else self._delta.new_full((self.batch, WIDTH, 3), -1, dtype=torch.int32)
            )
            for t in self._parts
        ]
        return _compact(torch.cat(parts, dim=1), self._delta)

    def read(self, codes):
        if (
            not codes.is_cpu
            or codes.dtype != torch.long
            or codes.ndim != 2
            or len(codes) != self.batch
            or not ((codes >= 0) & (codes < POSTINGS)).all()
        ):
            raise ValueError("invalid bucket matrix")
        group = codes // WIDTH
        local = (codes % WIDTH)[..., None].expand(-1, -1, 3)
        old = codes.new_full((*codes.shape, 3), -1, dtype=torch.int32)
        for j, part in enumerate(self._parts):
            if part is not None:
                old = torch.where((group == j)[..., None], part.gather(1, local), old)
        return _merge_rows(old, self._delta, codes)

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
        phase = (self.phase + 1) % PERIOD
        if phase % STEP:
            return Striped(self.pages + 2, self._parts, events, phase)
        group = (phase // STEP - 1) % PARTS
        low = group * WIDTH * STRIDE
        touched = (events >= low) & (events < low + WIDTH * STRIDE)
        # Valid events in this shard remain contiguous and sorted. Padding on both
        # sides offers -1 only. Remove these rows after folding in their postings.
        local = (events - low).masked_fill(~touched, SENTINEL)
        before = self._parts[group]
        current = _compact(before, local, width=WIDTH)
        parts = self._parts[:group] + (current,) + self._parts[group + 1 :]
        pending = events.masked_fill(touched, SENTINEL).sort(dim=1).values
        # After the fourth fold the oldest stripe was refreshed at most 3*STEP blocks
        # ago. Earlier, at most that many blocks exist. Everything beyond KEEP is padding.
        if pending.shape[1] > KEEP:
            pending = pending[:, :KEEP].clone()
        return Striped(self.pages + 2, parts, pending, phase)

"""Private, serial posting-list state for one unbranched sequence of aligned appends."""

import torch

from architecture import lexical


class PrivatePostings:
    """Working copy of a CPU prefix index, never a model state or a checkpoint input."""

    def __init__(self, batch, *, prior=None, offset=0):
        if (
            type(batch) is not int
            or batch < 1
            or type(offset) is not int
            or offset % 2
            or not 0 <= offset <= lexical.MAX_PAGES
            or bool(offset) != (prior is not None)
        ):
            raise ValueError("invalid batch or initial page offset")
        shape = (batch, *lexical.INDEX_SHAPE)
        if prior is None:
            self._table = torch.full(shape, -1, dtype=torch.int32)
        elif prior.is_cpu and prior.shape == shape and prior.dtype == torch.int32:
            self._table = prior.clone()
        else:
            raise ValueError("invalid initial lexical index")
        self.pages = offset

    @torch.no_grad()
    def append(self, ids):
        """Advance by two completed pages after all reads of the old prefix."""
        if (
            not ids.is_cpu
            or ids.dtype != torch.int32
            or ids.shape != (self._table.size(0), 2, 16)
            or self.pages + 2 > lexical.MAX_PAGES
            or not ((0 <= ids) & (ids < lexical.BUCKETS)).all()
        ):
            raise ValueError("requires exactly two CPU int32 pages with 18-bit IDs")
        for codes in lexical._buckets(ids).unbind(1):
            # Duplicate occurrences and hash collisions within this page carry identical
            # updates. Each component is nondecreasing as distinct pages arrive.
            old = self._table.gather(1, codes[..., None].expand(-1, -1, 2))
            update = torch.cat((torch.full_like(old[..., :1], self.pages), old), -1)
            self._table.scatter_reduce_(
                1, codes[..., None].expand_as(update), update, reduce="amax"
            )
            self.pages += 1

    def snapshot(self):
        """Publish a detached copy only at a fork. Exposing mutable storage is unsafe."""
        return self._table.clone()

    @torch.no_grad()
    def read(self, ids):
        """Call the unchanged lexical selector for the next block without a new snapshot."""
        if not 0 < self.pages < lexical.MAX_PAGES:
            raise ValueError("no history or no query capacity")
        return lexical.lookup(
            None, torch.tensor([self.pages]), self.pages, self._table, ids, self._table.size(0)
        )[0]

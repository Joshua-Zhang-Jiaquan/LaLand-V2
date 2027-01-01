"""One native lexical plan per segment. Store only the shortlist used for training."""

from dataclasses import dataclass

import torch

from architecture import lexical
from route_replay.plan import BLOCK, WIDTH, validate
from stream_cast.candidate import identity, require


@dataclass
class Counts:
    forward: int = 0
    replay: int = 0
    bytes: int = 0
    posting_refs_bytes: int = 0


def _pack(ranked, pos):
    require(
        ranked.dtype == torch.long
        and ranked.shape == (1, pos.numel(), lexical.CANDIDATES)
        and ranked.device == pos.device
        and lexical.MAX_PAGES == 32768
        and WIDTH == 16,
        "unexpected lexical ranking",
    )
    top = ranked[..., :WIDTH]
    lexical._require(
        ((top == -1) | ((top >= 0) & (top < pos[None, :, None] - 1) & (top < 32768))).all(),
        "invalid lexical predecessor",
    )
    return top.to(torch.int16, copy=True, memory_format=torch.contiguous_format)


class Cache:
    """Private to one immutable row. The existing checkpoint owns most posting references."""

    def __init__(self, source, vocab, segment):
        validate(source, vocab, segment)  # Check the original int64 IDs before any int32 cast.
        require(
            type(source) is torch.Tensor
            and not source.is_inference()
            and source._base is None
            and source.is_contiguous()
            and source.storage_offset() == 0
            and source.untyped_storage().nbytes() == source.numel() * source.element_size()
            and segment in (64, 4096),
            "expected an owned contiguous row at the original segment width",
        )
        self.source = source
        self.stamp = identity(source)
        self.vocab = vocab
        self.segment = segment
        self.counts = Counts()
        self.saved = {}
        self.prior = {0: None}

    def check(self):
        require(
            self.source is not None and identity(self.source) == self.stamp,
            "closed or changed lexical source",
        )

    @torch.no_grad()
    def lookup(self, replay, new, pos, offset, prior, ids, batch, *, skip, diagnostics, text_vocab):
        self.check()
        start = offset * lexical.PAGE
        n = pos.numel()
        end = start + BLOCK * n
        require(
            type(offset) is int
            and start % self.segment == 0
            and 0 <= start < end == min(start + self.segment, self.source.size(1))
            and offset in self.prior
            and (None if prior is None else identity(prior)) == self.prior[offset]
            and batch == 1
            and skip is False
            and diagnostics is None
            and text_vocab == self.vocab
            and pos.ndim == 1
            and pos.dtype == torch.long
            and new is not None
            and new.dtype == torch.int32
            and new.device == pos.device == self.source.device
            and new.shape == (1, 2 * n, lexical.PAGE)
            and ids.start == 0
            and ids.size(1) == offset + 2 * n,
            "unexpected lexical request, prefix or segment",
        )
        lexical._require(
            (new.reshape(1, -1) == self.source[:, start:end]).all()
            & (pos == torch.arange(offset, offset + 2 * n, 2, device=pos.device)).all(),
            "changed segment IDs or positions",
        )
        if replay:
            require(
                end <= self.counts.forward * self.segment and offset in self.saved,
                "missing or repeated lexical replay",
            )
            packed, stamp, posting = self.saved.pop(offset)
            require(
                identity(packed) == stamp and identity(posting) == self.prior[offset + 2 * n],
                "changed shortlist or posting",
            )
            self.counts.replay += 1
            return packed.long(), posting

        require(
            not self.counts.replay and start == self.counts.forward * self.segment,
            "out-of-order lexical forward",
        )
        ranked, posting = lexical.lookup(new, pos, offset, prior, ids, batch, text_vocab=text_vocab)
        packed = _pack(ranked, pos)
        require(
            posting.device == new.device
            and posting.dtype == torch.int32
            and posting.shape == (1, *lexical.INDEX_SHAPE)
            and (prior is None or posting.data_ptr() != prior.data_ptr())
            and packed.untyped_storage().nbytes() == end - start,
            "unexpected lexical output or alias",
        )
        self.prior[offset + 2 * n] = identity(posting)
        self.saved[offset] = (packed, identity(packed), posting)
        self.counts.forward += 1
        self.counts.bytes += packed.untyped_storage().nbytes()
        self.counts.posting_refs_bytes += posting.numel() * posting.element_size()
        # Keep the complete native result on the original forward.
        return ranked, posting

    def finish(self):
        self.check()
        require(
            not self.saved
            and self.counts.forward == self.counts.replay
            and self.counts.bytes == self.source.size(1)
            and self.counts.forward == len(range(0, self.source.size(1), self.segment)),
            "incomplete lexical replay",
        )

    def close(self):
        self.source = None
        self.saved.clear()
        self.prior.clear()

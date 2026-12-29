"""Prepare the exact detached lexical shortlist once from one clean training row."""

import torch

from architecture import archive, lexical


BLOCK = 2 * lexical.PAGE
WIDTH = 16
LIMIT = lexical.MAX_PAGES * lexical.PAGE


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate(ids, text_vocab, tile):
    require(
        type(tile) is int
        and 0 < tile <= 4096
        and tile % BLOCK == 0
        and type(text_vocab) is int
        and 0 < text_vocab <= lexical.BUCKETS,
        "unsupported tile or vocabulary",
    )
    require(
        isinstance(ids, torch.Tensor)
        and ids.dtype == torch.long
        and ids.layout == torch.strided
        and ids.device.type in ("cpu", "cuda")
        and ids.ndim == 2
        and ids.shape[0] == 1
        and 0 < ids.shape[1] <= LIMIT
        and ids.shape[1] % BLOCK == 0,
        "expected one nonempty block-aligned long row through 524288 positions",
    )
    # Check before the narrowing conversion. Even a wrapped, otherwise valid ID is an error.
    lexical._require(((ids >= 0) & (ids < text_vocab)).all(), "out-of-range clean ID")


@torch.no_grad()
def shortlists(ids, *, text_vocab, tile=4096):
    """Return [1,n/32,16] i16 with no alias of the source row or the temporary postings.

    Within each tile the native index takes only distinct earlier postings.
    A block uses the preceding page to query and excludes that page from
    the older candidates. Passing a contiguous prefix changes only the
    physical work of ID gathering, never the order or score of a candidate.
    """
    validate(ids, text_vocab, tile)
    n = ids.size(1)
    raw = ids.to(torch.int32).reshape(1, n // lexical.PAGE, lexical.PAGE)
    result = torch.empty((1, n // BLOCK, WIDTH), dtype=torch.int16, device=ids.device)
    prior = None
    for begin in range(0, n, tile):
        end = min(begin + tile, n)
        a, b = begin // lexical.PAGE, end // lexical.PAGE
        pos = torch.arange(a, b, 2, device=ids.device)
        ranked, prior = lexical.lookup(
            raw[:, a:b], pos, a, prior, archive.Pages((raw[:, :b],)), 1, text_vocab=text_vocab
        )
        # The largest possible page number is 32767. Use -1 for a vacant slot.
        result[:, begin // BLOCK : end // BLOCK].copy_(ranked[..., :WIDTH])
    return result

"""A label-independent order control over two historical pages."""

import torch

from architecture import lexical
from architecture.archive import Pages
from data import check
from one_index.lookup import History

VERSION = "revision-order-suffix-four-v1"


def candidates(query, pair, pages):
    """Input axes are [batch, block, ...]. See only visible, complete page IDs."""
    check(
        query.ndim == 3
        and query.size(-1) == 16
        and pair.shape == (*query.shape[:2], 2)
        and pages.shape == (*pair.shape, 16)
        and pair.dtype == torch.long,
        "invalid addresses",
    )
    # Never compare the continuations. Consider cue starts only at slots 0 through 11.
    matches = (pages[..., :-1].unfold(-1, 4, 1) == query[..., None, None, -4:]).all(-1)
    usable = ((matches.sum(-1) == 1) & (pair >= 0)).all(-1)
    usable &= pair[..., 0] != pair[..., 1]
    reverse = pair.flip(-1)
    newer = usable & (pair[..., 0] < pair[..., 1])
    older = usable & (pair[..., 0] > pair[..., 1])
    return (
        usable,
        torch.where(newer[..., None], reverse, pair),
        torch.where(older[..., None], reverse, pair),
    )


@torch.inference_mode()
def lookup(pages, cuts):
    """Native 62 postings with packed absolute prefix cutoffs. No hidden state or labels."""
    check(
        pages.ndim == 3
        and pages.size(-1) == 16
        and pages.dtype == torch.int32
        and pages.size(1) <= lexical.MAX_PAGES
        and len(pages) > 0
        and ((pages >= 0) & (pages < 248070)).all()
        and cuts.dtype == torch.long
        and cuts.ndim == 1
        and len(cuts) > 0
        and cuts.device == pages.device
        and ((cuts >= 4) & (cuts <= pages.size(1)) & (cuts % 2 == 0)).all(),
        "invalid history",
    )
    index = History(pages, 0, None)
    archive = Pages((pages,))
    query = pages.index_select(1, cuts - 1)
    raw = index.read(lexical._buckets(query), cuts, 2)
    native = lexical._rerank(query, raw, archive, cuts)[..., :2]
    check(
        ((native >= 0) & (native < cuts[None, :, None] - 1)).all()
        and (native[..., 0] != native[..., 1]).all(),
        "noncausal pair",
    )
    eligible, newer, older = candidates(query, native, archive.fetch(native).long())
    return native, eligible, newer, older

"""Opt-in CPU-only adapter for synthetic use in a scoped lookup replacement."""

import torch

from architecture import lexical
from architecture.lexical import lookup as frozen_lookup

from .index import EVENTS, PERIOD, TABLE_BYTES, Snapshot
from .striped import PARTS, STEP, Striped


def lookup(
    new,
    pos,
    offset,
    prior,
    ids,
    batch,
    *,
    skip=False,
    diagnostics=None,
    text_vocab=lexical.BUCKETS,
    storage=Snapshot,
):
    """Match the frozen lexical selector. Only streaming state representation changes."""
    if (
        storage not in (Snapshot, Striped)
        or torch.is_grad_enabled()
        or not pos.is_cpu
        or pos.dtype != torch.long
        or pos.ndim != 1
        or type(offset) is not int
        or offset < 0
        or offset % 2
        or type(batch) is not int
        or batch < 1
        or type(text_vocab) is not int
        or not 0 < text_vocab <= lexical.BUCKETS
    ):
        raise ValueError("aligned CPU inference only")
    if (prior is None) != (offset == 0) or (
        prior is not None
        and (not isinstance(prior, storage) or prior.pages != offset or prior.batch != batch)
    ):
        raise ValueError("prefix mismatch")
    s = pos.numel()
    n = 0 if new is None else 2 * s
    if (
        s < 1
        or offset + 2 * s > lexical.MAX_PAGES
        or (new is None and (s != 1 or skip))
        or not torch.equal(pos, offset + torch.arange(0, 2 * s, 2))
    ):
        raise ValueError("invalid block positions")
    if offset + n and (
        ids is None
        or ids.start
        or ids.size(1) != offset + n
        or any(
            not x.is_cpu
            or x.dtype != torch.int32
            or x.ndim != 3
            or x.size(0) != batch
            or x.size(2) != 16
            for x in ids.chunks
        )
    ):
        raise ValueError("expected a matching raw ID archive")

    old = storage.empty(batch) if prior is None else prior
    compact = False
    if s > 1:
        # Retain the original segment sort and its strictly causal internal predecessors.
        dense = None if prior is None else prior._borrow()
        ranked, table = frozen_lookup(
            new, pos, offset, dense, ids, batch, skip=skip, text_vocab=text_vocab
        )
        if storage is Striped:
            carry = Striped.import_dense(table, offset + n)
        else:
            carry = Snapshot(offset + n, table, table.new_empty((batch, 0), dtype=torch.long))
        # Only the final persistent result counts here. Dense fallback materializations
        # are separate scratch and may outweigh savings during long packed prefill.
        allocation = batch * TABLE_BYTES
    else:
        ranked = None
        if not skip:
            if not offset:
                ranked = pos.new_full((batch, 1, lexical.CANDIDATES), -1)
            else:
                recent = ids.fetch((pos - 1)[None, :, None].expand(batch, -1, -1)).squeeze(2)
                codes = lexical._buckets(recent[:, 0])
                # Rank zero is always the recent page itself, supplied separately as K/V.
                postings = old.read(codes)[..., 1:].reshape(batch, 1, lexical.CANDIDATES)
                ranked = lexical._rerank(recent, postings, ids, pos)
        carry = prior if new is None else old.append(new, text_vocab=text_vocab)
        allocation = 0
        if new is not None:
            compact = carry.phase % STEP == 0 if storage is Striped else old.buffered + 1 == PERIOD
            table = TABLE_BYTES // PARTS if storage is Striped else TABLE_BYTES
            allocation = batch * (int(compact) * table + EVENTS * 8 * carry.buffered)
    if diagnostics is not None:
        diagnostics["lexical_cow"] = dict(
            new_snapshot_bytes=allocation,
            resident_bytes=0 if carry is None else carry.resident,
            buffered=0 if carry is None else carry.buffered,
            compact=compact,
            packed_fallback=bool(s > 1),
        )
    return ranked, carry


def begin_decode(state, *, storage=Snapshot):
    """Adopt a complete native lexical prefix exactly once, after packed prefill."""
    if torch.is_grad_enabled() or storage not in (Snapshot, Striped):
        raise ValueError("inference only")
    if state is None:
        return None
    pages = state.keys.size(1)
    if (
        not torch.is_tensor(state.index)
        or state.copy_ids is None
        or state.copy_ids.start
        or state.copy_ids.size(1) != pages
        or state.keys.start
    ):
        raise ValueError("requires an untrimmed native lexical prefix")
    return state._replace(index=storage.import_dense(state.index, pages))


def end_decode(state):
    """Export a dense independent index for subsequent calls to the unmodified native model."""
    if torch.is_grad_enabled():
        raise ValueError("inference only")
    if state is None:
        return None
    if not isinstance(state.index, (Snapshot, Striped)) or state.index.pages != state.keys.size(1):
        raise ValueError("requires a matching prefix")
    return state._replace(index=state.index.dense())

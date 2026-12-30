"""Single-row last-token intervention. The caller retains ownership of the immutable prefix."""


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _tensor(x, shape):
    import torch

    return isinstance(x, torch.Tensor) and x.device.type == "cpu" and tuple(x.shape) == shape


def _archive(pages, n):
    from architecture.archive import Pages

    return isinstance(pages, Pages) and pages.start == 0 and pages.size(1) == n


def _legal(pair, frontier):
    # The page immediately before the block is always supplied by the control.
    _check(
        type(pair) is tuple
        and len(pair) == 2
        and all(type(page) is int and 0 <= page < frontier - 1 for page in pair)
        and pair[0] != pair[1],
        "Expected two different real pages strictly older than recency",
    )
    return pair


def _cursor(state, pending):
    import torch
    from controls.network import State
    from controls.sparse import Index

    _check(
        isinstance(state, State)
        and type(state.length) is int
        and state.length % 32 == pending
        and isinstance(state.index, Index),
        "Unexpected control state or open block",
    )
    index = state.index
    pages = (state.length - pending) // 16
    frontier = pages if pending else pages - 2
    _check(
        frontier >= 4
        and _archive(index.keys, pages)
        and _tensor(index.buckets, (1, 4, 4096, 17))
        and index.buckets.dtype == torch.int32
        and isinstance(index.pending, torch.Tensor)
        and index.pending.ndim == 3
        and index.pending.shape[:2] == (1, pending)
        and all(
            _tensor(x, (1, 1, n)) and x.dtype == torch.long
            for x, n in ((index.selected, 2), (index.shortlist, 16), (index.candidates, 64))
        ),
        "Inconsistent single-row page index",
    )
    pair = _legal(tuple(index.selected[0, 0].tolist()), frontier)
    if pending:
        _check(
            torch.equal(index.selected, index.shortlist[:, :, :2]), "Expected a native open block"
        )
    return pair


def _geometry(model, state, pending):
    from controls.network import Control
    from controls.attention import LayerCache

    _check(
        isinstance(model, Control)
        and not model.training
        and model.cfg.family in ("sparse", "hybrid")
        and model.cfg.decoder == "ar"
        and model.table.weight.device.type == "cpu",
        "Expected an evaluated CPU sparse or hybrid control",
    )
    cfg = model.cfg
    pages = (state.length - pending) // 16
    _check(
        (cfg.block_size, cfg.page_size) == (32, 16)
        and state.length + int(bool(pending)) + 4 <= cfg.max_seq
        and _tensor(state.last, (1, 1, cfg.d_model))
        and _tensor(state.index.pending, (1, pending, cfg.embed_width))
        and len(state.layers) == cfg.layers,
        "Unexpected block, length or batch geometry",
    )
    partial = (1, cfg.kv_heads, pending, cfg.dh)
    memory = (1, 1, cfg.kv_heads, 2 * cfg.dh, cfg.dh + 1)
    for layer in state.layers:
        _check(
            isinstance(layer, LayerCache)
            and _archive(layer.keys, pages)
            and _archive(layer.values, pages)
            and _tensor(layer.partial_k, partial)
            and _tensor(layer.partial_v, partial)
            and all(
                (_tensor(x, memory) if cfg.family == "hybrid" else x is None)
                for x in (layer.state, layer.prior)
            ),
            "Layer cache does not match the original frontier",
        )


def native_pair(state):
    """Return the ordered selected IDs before the 32nd visible token of an open block."""
    return _cursor(state, 31)


def fork(model, state, last, pair):
    """Commit one visible [1,1] long ID with an alternate pair on a fresh State and Index."""
    import torch

    native_pair(state)
    _geometry(model, state, 31)
    _legal(pair, (state.length - 31) // 16)
    _check(
        _tensor(last, (1, 1))
        and last.dtype == torch.long
        and 0 <= last.item() < model.cfg.text_vocab,
        "Expected exactly one visible text ID",
    )
    selected = state.index.selected.new_tensor(pair).view(1, 1, 2)
    branch = state._replace(index=state.index._replace(selected=selected))
    # The fork already owns its pair. Supplying it again exercises the native
    # force checks for bounds, uniqueness and agreement with the open block.
    committed = model.commit(last, branch, diagnostics={"force": selected.clone()})
    _check(
        committed.length == state.length + 1 and _cursor(committed, 0) == pair,
        "Last-token commit changed the requested pair or offset",
    )
    return committed


def decode(model, committed_state, *, seed=42):
    """Return four greedy IDs and first-token logits using the deployed continuation."""
    import torch
    from evaluation.controls import _next

    pair = _cursor(committed_state, 0)
    _geometry(model, committed_state, 0)
    _check(type(seed) is int and 0 <= seed < 2**32, "Invalid continuation seed")
    ids, first, route = _next(model, committed_state, seed)
    _check(
        tuple(route["pages"]) == pair
        and _tensor(ids, (4,))
        and ids.dtype == torch.long
        and _tensor(first, (1, model.cfg.text_vocab))
        and first.dtype == torch.float32,
        "Unexpected deployed control output",
    )
    return ids, first[0]

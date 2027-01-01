"""One prefix-only native query, checked against a direct chronological scan."""

from . import V, check_prefix, need, read


def _weights(page):
    # The last occurrence of each raw event determines its query weight.
    out = {t: 16 + j for j, t in enumerate(page)}
    out.update({(page[j-1], page[j]): 2 * (16 + j) for j in range(1, 16)})
    return out


def _bucket(event):
    if isinstance(event, int):
        return event
    a, b = event
    return (1 << 18) + ((a * 1000003 ^ b * 104729) % (1 << 18))


def direct(prefix):
    """Two distinct predecessors per bucket, exact feature matches, latest tie break."""
    check_prefix(prefix)
    query = _weights(prefix[-16:])
    wanted = {_bucket(key): [] for key in query}
    recent = len(prefix) // 16 - 1
    candidates = {}
    for j in range(recent - 1, -1, -1):
        events = _weights(prefix[16*j:16*j+16])
        for bucket in set(map(_bucket, events)) & wanted.keys():
            if len(wanted[bucket]) < 2:
                wanted[bucket].append(j)
                candidates[j] = events
    scores = [(sum(query[k] for k in events.keys() & query.keys()), j)
              for j, events in candidates.items()]
    ranked = [j for score, j in sorted(scores, reverse=True) if score]
    for j in (recent - 1, recent - 2):
        if j >= 0 and j not in ranked:
            ranked.append(j)
    return tuple((ranked + [-1, -1])[:2])


def native(prefixes, *, enabled=True, future=None):
    """Use the original lexical index and routing. Future is solely an audit fixture."""
    import torch
    from architecture import archive, lexical, routing
    from model import valid_tokens
    from state_loop.model import preset

    need(type(enabled) is bool and len(prefixes) in (1, 4), "one CPU row or quartet")
    for x in prefixes:
        check_prefix(x)
    need(len({len(x) for x in prefixes}) == 1 and torch.get_num_threads() == 1
         and torch.get_default_device().type == "cpu", "expected matched one-thread CPU prefixes")
    cfg = preset("P2", "tiny")
    need(cfg.retrieval == "lexical" and cfg.text_vocab == V and cfg.page_size == 16
         and cfg.block_size == 32, "unexpected selector")
    n = len(prefixes)
    opts = dict(text_vocab=V)
    if future is not None:
        need(type(future) is bytes and len(future) == 32 and max(future) < V, "invalid audit block")
    ids = torch.tensor([list(x + (future or b"")) for x in prefixes], dtype=torch.int32,
                       device="cpu").view(n, -1, 16)
    pos = torch.arange(0, ids.size(1), 2, device="cpu")
    pages = archive.Pages((ids,))
    if future is None:
        _, cache = lexical.lookup(ids, pos, 0, None, pages, n, skip=True, **opts)
        pos = pos[-1:] + 2
        found, _ = lexical.lookup(None, pos, ids.size(1), cache, pages, n, **opts)
    else:
        found, _ = lexical.lookup(ids, pos, 0, None, pages, n, **opts)
    q = torch.empty((n, len(pos), 0), device="cpu")
    chosen, _ = routing.select(cfg, q, None, pos, found, {"no_sparse": not enabled})
    addresses = chosen[:, -1]
    validity = valid_tokens(addresses, 16)
    result = []
    for prefix, addr, valid in zip(prefixes, addresses.tolist(), validity.tolist(), strict=True):
        result.append((tuple(addr), read(prefix, tuple(addr), tuple(valid), enabled=enabled)))
    return tuple(result)


def checked(prefixes, *, audit=False):
    rows = native(prefixes)
    need([x[0] for x in rows] == [direct(x) for x in prefixes], "lexical disagreement")
    if audit:
        for future in (bytes(32), bytes(range(1, 33))):
            need(native(prefixes, future=future) == rows, "lookahead or parallel lookup changed")
        need(native(prefixes[::-1]) == rows[::-1], "permutation dependence")
        need(tuple(native((x,))[0] for x in prefixes) == rows, "batch dependence")
        need(native(prefixes, enabled=False) == (((-1, -1), (None, None)),) * len(prefixes),
             "disabled access")
    return rows

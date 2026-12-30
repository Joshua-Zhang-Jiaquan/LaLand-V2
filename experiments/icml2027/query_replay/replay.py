"""Index-only CPU replay. No decoder, answer prefix, gradients or per-case output."""

from .binding import FIELDS, LANGUAGES, require


def _route(table, planes, ids, past, offset):
    import torch
    from controls import sparse

    vec = table.index_select(0, ids)[None]
    require(torch.isfinite(vec).all().item(), "nonfinite embedding")
    _, index = sparse.route(vec, planes, past, offset)
    return index


def _snapshot(index):
    from controls import sparse

    diag = {}
    sparse.report(index, diag)
    out = {}
    for k, width in zip(FIELDS, (64, 16, 2, 4), strict=True):
        require(diag[k].shape == (1, 1, width), "wrong route dimensions")
        out[k] = tuple(diag[k][0, 0].tolist())
    require(out["selected"] == out["shortlist"][:2], "changed selected pair")
    return out


def _routes(table, planes, intact, other, vocab):
    """Route both histories with exactly the same 4,096-ID grouping as Control.commit."""
    import torch

    n = len(intact)
    require(
        n >= 64
        and n % 32 == 0
        and intact.ndim == 1
        and other.shape == (8,)
        and not torch.equal(intact[-8:], other),
        "invalid query intervention",
    )
    for ids in (intact, other):
        require(
            ids.dtype == torch.long and ids.min().item() >= 0 and ids.max().item() < vocab,
            "invalid prompt ID",
        )
    offset = (n - 1) // 4096 * 4096
    shared = None
    for start in range(0, offset, 4096):
        shared = _route(table, planes, intact[start : start + 4096], shared, start)

    def branch(last):
        state = _route(table, planes, last, shared, offset)
        snapshot = _snapshot(state)
        later = [_snapshot(_route(table, planes, last.new_tensor([i]), state, n)) for i in (0, 1)]
        require(later[0] == later[1], "placeholder affected next route")
        return snapshot, later[0]

    end = intact[offset:]
    first, second = branch(end)
    alternate, changed = branch(torch.cat((end[:-8], other)))
    require(first == alternate, "final-key edit changed first route")
    return first, second, changed


def _event(routes, pos):
    """Use evidence position solely for membership after both selections."""
    first, second, changed = routes
    event = {}
    for k in FIELDS:
        target = pos // (128 if k == "regions" else 16)
        event[k] = (target in first[k], target in second[k], second[k] != changed[k])
    return event


def _summary(events, gpu):
    counts = {}
    for k in FIELDS:
        before, after, changed = zip(*(event[k] for event in events), strict=True)
        both = sum(a and b for a, b in zip(before, after, strict=True))
        counts[k] = dict(
            first=sum(before),
            next=sum(after),
            both=both,
            gains=sum(after) - both,
            losses=sum(before) - both,
            neither=len(events) - sum(before) - sum(after) + both,
            next_changed_by_edit=sum(changed),
            published_gpu_first=gpu[k],
            cpu_minus_gpu_first=sum(before) - gpu[k],
        )
    return dict(
        queries=len(events),
        first_changed_by_edit=0,
        placeholder_pairs_verified=2 * len(events),
        routes=counts,
    )


def summarize(rows, gpu):
    require(
        set(rows) == set(gpu) == set(LANGUAGES) and all(len(rows[k]) == 20 for k in LANGUAGES),
        "incomplete development panel",
    )
    domains = {k: _summary(rows[k], gpu[k]) for k in LANGUAGES}
    overall = _summary(
        [r for k in LANGUAGES for r in rows[k]],
        {m: sum(gpu[k][m] for k in LANGUAGES) for m in FIELDS},
    )
    match = all(
        row["cpu_minus_gpu_first"] == 0 for d in domains.values() for row in d["routes"].values()
    )
    return dict(domains=domains, overall=overall, published_domain_counts_match=match)


def run(slot, expected, checkpoint, data):
    import torch
    import evaluate
    from architecture import archive
    from data import PANEL
    from .binding import SOURCE, load

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode(), torch.device("cpu"), torch.autocast("cpu", enabled=False):
        table, cfg, gpu, digest = load(slot, expected, checkpoint)
        planes = archive.projections(cfg.embed_width, cfg.index_seed, table.device)
        docs = evaluate.panel(data)
        rows = {k: [] for k in LANGUAGES}
        require(tuple(evaluate.DOMAINS[:2]) == LANGUAGES, "unexpected development order")
        for d, name in enumerate(LANGUAGES):
            for j in range(20):
                trials, _, pos = evaluate.probe(docs[d, j], 16384, j, 4200 + 100 * d + j)
                require(trials.shape == (4, 16352), "invalid development prefix")
                intact = torch.from_numpy(trials[0].astype("int64"))
                other = torch.from_numpy(trials[3, -8:].astype("int64"))
                routes = _routes(table, planes, intact, other, cfg.text_vocab)
                require(
                    0 <= pos < len(intact) - 12 and pos % 128 == 0, "invalid development placement"
                )
                rows[name].append(_event(routes, pos))
        return dict(
            version="query-timing-dev-v1",
            slot=slot,
            family=cfg.family,
            split="development",
            step=512,
            span=16384,
            source=SOURCE,
            checkpoint=digest,
            report=expected,
            panel=PANEL,
            torch=str(torch.__version__),
            device="cpu",
            precision="float32",
            primary="selected",
            **summarize(rows, gpu),
        )

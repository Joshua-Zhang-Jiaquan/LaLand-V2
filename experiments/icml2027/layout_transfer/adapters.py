"""Adapters consume only immutable synthetic prefixes and caller-supplied CPU readers."""

import numpy as np

from .panel import PAGE, WIDTH, require
from .score import Readout


def routes(prefix):
    from bridge_probe.conditional import ConditionalIndex

    require(prefix.ndim == 2 and prefix.shape[1] == WIDTH, "synthetic extent")
    lexical = []
    protected = []
    for row in prefix:
        choice = ConditionalIndex().extend(row).compare_routes()
        require(choice.lexical[0] == choice.protected[0], "changed leading page")
        lexical.append(choice.lexical)
        protected.append(choice.protected)
    return np.asarray(lexical, dtype=np.int64), np.asarray(protected, dtype=np.int64)


def fixed_slot(prefix):
    """Deliberately inflexible position baseline on the actual raw-ID search."""
    lexical, protected = routes(prefix)
    bank = prefix.reshape(len(prefix), -1, PAGE)

    def extract(pages):
        key = pages[:, 0]
        require(np.all(key >= 0), "empty historical slot")
        found = bank[np.arange(len(prefix)), key, 8:12]
        mask = np.zeros_like(pages, dtype=bool)
        mask[:, 0] = True
        return Readout(pages, found, mask)

    return dict(
        lexical_first=extract(lexical),
        protected_first=extract(protected),
        protected_reversed=extract(protected[:, ::-1]),
    )


def frozen_addresses(frozen, *, companion=None):
    """Use a caller-owned chain_dev.mix.Frozen-compatible object. Never load parameters."""
    import torch
    from chain_pointer.reader import read_prefix

    def cpu(x):
        require(x.device.type == "cpu", "CPU reader required")
        return x.detach().numpy().copy()

    @torch.inference_mode()
    def predict(prefix):
        require(torch.get_num_threads() == 1, "set OMP_NUM_THREADS=1 before importing torch")
        lexical, protected = routes(prefix)
        clean = torch.from_numpy(prefix.astype(np.int64, copy=True))

        def get(pages):
            return read_prefix(clean, torch.from_numpy(pages.copy()))

        def top(net, pair, **options):
            return cpu(net(pair, **options).top(pair)[:, :4])

        out = {}
        for name, pages in (("lexical", lexical), ("protected", protected)):
            pair = get(pages)
            first_pages = pages.copy()
            first_pages[:, 1] = -1
            first = get(first_pages)
            active = first_pages >= 0
            full_scores = top(frozen.reader, pair)
            first_scores = top(frozen.reader, first)
            out[name + "_first"] = Readout(pages, first_scores, active)
            out[name + "_both"] = Readout(pages, full_scores)
            items = list(zip(cpu(pair.visible), cpu(pair.tokens), cpu(pair.positions), strict=True))
            _, gated, use = frozen.address(items)
            use = cpu(use)
            chosen = cpu(gated)
            require(
                use.shape == (len(prefix),)
                and use.dtype.kind == "b"
                and np.array_equal(chosen, np.where(use[:, None], full_scores, first_scores)),
                "selector changed a fixed support prediction",
            )
            selected = active.copy()
            selected[:, 1] = use
            out[name + "_selected"] = Readout(pages, chosen, selected)
            if name == "protected":
                out["protected_reversed"] = Readout(
                    pages[:, ::-1], top(frozen.reader, pair.reverse())
                )
                if companion is not None:
                    out["companion"] = Readout(pages, top(companion, pair))
                    out["companion_no_rank"] = Readout(pages, top(companion, pair, no_rank=True))
        return out

    return predict

"""Compare a buffered distant exchange with the same recipient and ordered reads."""

import numpy as np
import torch

from donor_65.members import require
from donor_65.score import read
from source_far.observation import ObserveZero, differences, native

from . import GUARD, LENGTH, SHORT, TARGETS


def history(x, source, dest, tail):
    """Keep one additional recipient window before the short view."""
    cut = x.size(1) - tail - GUARD
    return torch.cat((x[source : source + 1, :cut], x[dest : dest + 1, cut:]), dim=1)


def full_view(model, full, state, force, audit, offset):
    pages, live, first = native(model, full, state, audit)
    require(bool((force >= offset // 16).all()), "nonlocal short address")
    _, forced, _ = read(model, full, state, force)
    equal = (force == pages).all(-1).flatten()
    match = equal.repeat_interleave(32)
    require(
        torch.equal(live[:, match], forced[:, match]),
        "identical ordered reads changed loss",
    )
    observe = ObserveZero(model)
    blank = read(observe, full, state, force, True)
    # Preserve the decoder inputs, not the entire storage of long sequence views.
    packet = tuple(t.clone() for t in observe.packet)
    if audit:
        # An independent, unsegmented writer must reproduce the decisions and losses.
        direct = read(model, full, model.commit(full[:, :-TARGETS]))
        require(
            torch.equal(live, direct[1]) and torch.equal(pages, direct[0]),
            "staged prefix drift",
        )
    regions = torch.stack(
        [
            (pages * 16 < offset - GUARD).any(-1).flatten(),
            (((pages * 16 >= offset - GUARD) & (pages * 16 < offset)))
            .any(-1)
            .flatten(),
            ~equal,
        ]
    )
    return torch.cat((live, first, forced, blank[None])), packet, regions, pages


@torch.inference_mode()
def measure(model, x, *, audit=False, tail=SHORT):
    """A paired 131K observation or a generated tiny reference with identical alignment."""
    require(
        not model.training
        and not model.cfg.hierarchy
        and model.cfg.rounds == 2
        and model.cfg.correction == "surviving"
        and model.cfg.retrieval == "lexical"
        and model.cfg.alignment
        and model.cfg.location == "local"
        and model.cfg.decoder == "ar"
        and len(model.encoder) == 1
        and model.encoder[0].window == GUARD
        and x.device.type == "cpu"
        and x.dtype == torch.long
        and x.ndim == 2
        and x.size(0) == 2
        and (x.size(1), tail) in ((LENGTH, SHORT), (12288, 4096))
        and bool(((0 <= x) & (x < model.cfg.text_vocab)).all()),
        "expected an aligned reciprocal F2 pair",
    )
    offset = x.size(1) - tail
    local = []
    for i in range(2):
        suffix = x[i : i + 1, offset:]
        pages, live, first = native(
            model, suffix, model.commit(suffix[:, :-TARGETS]), audit
        )
        local.append((pages + offset // 16, torch.cat((live, first))))

    outcomes = [[None, None], [None, None]]
    chunk = offset - 4096
    for source in range(2):
        common = model.commit(x[source : source + 1, :chunk])
        for dest in (source, 1 - source):
            view = history(x, source, dest, tail)
            # Finish the partial donor using a 256-token buffer in the last 4K chunk.
            # This preserves exactly the chunk boundaries of the unsegmented prefill.
            past = model.commit(view[:, chunk:offset], state=common)
            past = model.commit(view[:, offset:-TARGETS], state=past)
            outcomes[dest][source ^ dest] = full_view(
                model, view, past, local[dest][0], audit, offset
            )
            del past
        del common
    scores, flags, routes = [], [], []
    for i, (_, short) in enumerate(local):
        (original, a, regions, ordered), (swapped, b, other, donated) = outcomes[i]
        routes.append(torch.cat((local[i][0], ordered, donated)).tolist())
        changed = differences(a, b)
        v = torch.cat((short, original, swapped))
        require(
            v.shape == (18, TARGETS)
            and v.dtype == torch.float32
            and torch.isfinite(v).all()
            and (v >= 0).all(),
            "invalid NLL",
        )
        scores.append(v.numpy())
        flags.append(torch.cat((regions, other, changed[None])).numpy())
    return np.stack(scores), np.stack(flags), routes

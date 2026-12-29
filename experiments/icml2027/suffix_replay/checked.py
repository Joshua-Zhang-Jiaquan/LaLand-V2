"""Synthetic causal memory scan and suffix replay under streaming checkpointing."""

from typing import NamedTuple
import torch

import model
from architecture import memory
from architecture.archive import Pages
from architecture.network import stream_checkpoint
from .suffix import apply


class Prior(NamedTuple):
    full: torch.Tensor
    prior: torch.Tensor
    history: object
    delay: object = None


class Cursor(NamedTuple):
    recurrent: Prior
    keys: Pages
    values: Pages
    suffix: object


def segment(k, v, f, w, chosen, offset, width, past):
    if offset % 2 or k.size(1) % 2:
        raise ValueError("align 32-token blocks")
    if (past is None and offset) or (past is not None and past.keys.size(1) != offset):
        raise ValueError("prefix and cursor disagree")
    pos = torch.arange(offset, offset + k.size(1), 2)
    keys = Pages.append(None if past is None else past.keys, k)
    values = Pages.append(None if past is None else past.values, v)
    per = model.state_of(k, v)
    scan = memory.scan(per, f, w, None if past is None else past.recurrent)
    native, rk, rv, valid, bg = memory.partition(scan, pos, chosen, keys, values, "surviving")
    state, carry, used = apply(
        native,
        scan.full,
        scan.old,
        per,
        f,
        w,
        chosen,
        pos,
        None if past is None else past.suffix,
        width,
    )
    cursor = Cursor(Prior(scan.final, scan.prior, scan.history), keys, values, carry)
    return (native, state, rk, rv, valid, bg, used), cursor


def stream(inputs, chosen, width, cut, group=1, checkpoint=False):
    if cut < 2 or cut % 2 or group < 1:
        raise ValueError("paired cuts and positive group required")
    k, v, f, w = inputs
    n = k.size(1)

    def replay(start, stop, past):
        results = []
        for i in range(start, stop, cut):
            j = min(i + cut, stop)
            args = (
                k[:, i:j],
                v[:, i:j],
                None if f is None else f[:, i:j],
                None if w is None else w[:, i:j],
                chosen[:, i // 2 : j // 2],
                i,
                width,
                past,
            )
            out, past = stream_checkpoint(segment, *args) if checkpoint else segment(*args)
            results.append(out)
        return results, past

    rows = []
    prior = None
    for i in range(0, n, group * cut):
        args = (i, min(i + group * cut, n), prior)
        outputs, prior = (
            stream_checkpoint(replay, *args) if checkpoint and n > group * cut else replay(*args)
        )
        rows.extend(outputs)
    return tuple(torch.cat(part, 1) for part in zip(*rows, strict=True)), prior

"""Optional positive backgrounds for the original, unchanged selected pair.

Synthetic CPU and shape-only implementation. No model registration.
"""

from typing import NamedTuple

import torch


class Carry(NamedTuple):
    boundary: torch.Tensor
    writes: object
    decay: object


def check_width(width):
    if type(width) is not int or not (width == 3 or 4 <= width <= 64 and width % 2 == 0):
        raise ValueError("use three or an even width in [4,64]")


def start(per, width, forget):
    check_width(width)
    b, _, *shape = per.shape

    def zero(n):
        return per.new_zeros(b, n, *shape)

    boundary = zero(1 if width == 3 else width // 2)
    writes = None if width == 3 else zero(width)
    decay = None
    if forget is not None:
        decay = per.new_ones(b, 2 if width == 3 else width, *shape[:-1], 1)
    return Carry(boundary, writes, decay)


def eligible(chosen, pos, width):
    """Only two distinct valid promotions entirely inside the suffix."""
    check_width(width)
    age = pos[None, :, None] - chosen
    allowed = (chosen >= 0) & (age >= 2) & (age <= width)
    return allowed.all(-1) & (chosen[..., 0] != chosen[..., 1])


def tail(x, n):
    return x.narrow(1, x.size(1) - n, n).clone()


def shifted(previous, current):
    """Use all prior boundaries up to this cut. Retain a compact exact tail."""
    a = previous.size(1)
    n = current.size(1)
    if a <= n:
        return torch.cat((previous, current.narrow(1, 0, n - a)), 1), tail(current, a)
    merged = torch.cat((previous, current), 1)
    return merged.narrow(1, 0, n), tail(merged, a)


def every_other(x, j, n):
    # One strided view. Keeping the leading batch axis out of the slice
    # avoids a second, redundant slice backward over the whole queue.
    return x.movedim(1, 0)[j : j + 2 * n : 2].movedim(0, 1)


def apply(native, full, old, per, forget, write, chosen, pos, past, width):
    """One aligned segment. The caller computes the normal exact bank once.

    The two input scan states already exist in the surviving-correction path.
    Shapes follow architecture.memory.scan. The model guarantees causal,
    unique, aligned IDs. This diagnostic leaves other query shapes on native.
    """
    if native.device.type not in ("cpu", "meta"):
        raise ValueError("CPU or shape-only probes")
    if per.dtype != torch.float32 or per.ndim != 5 or per.size(1) != 2 * pos.numel():
        raise ValueError("one pair of FP32 page matrices per query")
    if (
        not pos.numel()
        or chosen.shape != (per.size(0), pos.numel(), 2)
        or chosen.dtype != torch.long
    ):
        raise ValueError("expected two previous IDs per block")
    if past is None:
        past = start(per, width, forget)
    if (past.decay is None) != (forget is None) or past.boundary.size(1) != (
        1 if width == 3 else width // 2
    ):
        raise ValueError("incompatible carry")
    positive = eligible(chosen, pos, width)
    n = pos.numel()
    next_decay = next_writes = None
    if width == 3:
        # old(p-2) already omits write p-3 and includes its decay.
        # The only remaining operations on its background are p-2 and p-1
        # decays. All three newest writes belong to the exact bank.
        state, boundary = shifted(past.boundary, old)
        if forget is not None:
            if past.decay.size(1) != 2:
                raise ValueError("expected exactly two preceding decays")
            decay, next_decay = shifted(past.decay, forget)
            pair = decay.unflatten(1, (n, 2))
            state = (state * pair.select(2, 0)) * pair.select(2, 1)
    else:
        # Begin at S_(p-width), then decay through every page, omitting
        # promoted writes and the mandatory most recent write.
        state, boundary = shifted(past.boundary, full)
        writes = per if write is None else per * write
        queue = torch.cat((past.writes, writes), 1)
        next_writes = tail(queue, width)
        if forget is not None:
            decay = torch.cat((past.decay, forget), 1)
            next_decay = tail(decay, width)
        for j in range(width):
            if forget is not None:
                state = state * every_other(decay, j, n)
            if j < width - 1:
                page = pos - (width - j)
                keep = (chosen != page[None, :, None]).all(-1)
                state = state + torch.where(
                    keep[..., None, None, None], every_other(queue, j, n), 0.0
                )
    # All lanes compute the native answer and the bounded replacement.
    # This avoids synchronization and data-dependent tensor sizes.
    corrected = torch.where(positive[..., None, None, None], state, native)
    return corrected, Carry(boundary, next_writes, next_decay), positive

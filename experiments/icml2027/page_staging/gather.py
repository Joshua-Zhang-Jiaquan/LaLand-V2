"""CPU model of gathering a selected subset of a page history.

Never issue a request for an invalid page. The previous bank is reusable
only by row at exactly the same (batch, first-block) position and IDs.
All payload counters are logical bytes. No real devices communicate.
"""

from dataclasses import dataclass

import torch

from resident_cache.storage import require


@dataclass(frozen=True)
class Bank:
    ids: torch.Tensor
    data: torch.Tensor
    visible: int


def gather(previous, current, prior, ids, *, extend, tail, counts):
    """Read pages into [batch, blocks, heads, 48, width] with immutable prefix semantics.

    previous contains only already committed pages. current holds the completed
    pages within this particular append. At least one source is nonempty.
    Duplicate requests are charged individually. No device placement occurs.
    """
    ref = current if previous is None else previous
    require(
        not torch.is_grad_enabled()
        and ref is not None
        and ref.device.type == "cpu"
        and ref.ndim == 5
        and ref.size(3) == 16
        and ref.dtype in (torch.float32, torch.bfloat16)
        and ids.ndim == 3
        and ids.size(2) == 3
        and ids.size(1) > 0
        and ids.size(0) == ref.size(0)
        and ids.device.type == "cpu"
        and ids.dtype == torch.long
        and type(tail) is bool
        and type(extend) is bool,
        "invalid staging inputs",
    )
    b, _, h, p, d = ref.shape
    if previous is not None and current is not None:
        require(
            current.shape[2:] == ref.shape[2:]
            and current.size(0) == b
            and current.device == ref.device
            and current.dtype == ref.dtype,
            "inconsistent writer",
        )
    n = 0 if previous is None else previous.size(1)
    total = n + (0 if current is None else current.size(1))
    size = h * p * d * ref.element_size()
    reuse = (
        extend
        and prior is not None
        and prior.visible == n
        and torch.equal(prior.ids, ids[:, :1])
        and bool((prior.ids < n).all())
    )
    start = int(reuse)
    if reuse:
        require(
            prior.data.shape == (b, 1, h, 3 * p, d)
            and prior.data.dtype == ref.dtype
            and prior.data.device == ref.device,
            "bad bank",
        )
        counts["reused_slots"] += 3 * b
        counts["reused_bytes"] += 3 * b * size
        counts["reused_valid_slots"] += int((prior.ids >= 0).sum())
    requested = ids[:, start:]
    if requested.numel():
        packs = ref.new_zeros((*requested.shape, h, p, d))
        for name, source, a, z in (("old", previous, 0, n), ("new", current, n, total)):
            if source is None:
                continue
            take = ((requested >= a) & (requested < z)).nonzero(as_tuple=True)
            rows = take[0]
            count = rows.numel()
            if count:
                selected = source[rows, requested[take] - a]
                require(selected.numel() * selected.element_size() == count * size, "packed size")
                packs[take] = selected
                counts[name + "_slots"] += count
                counts[name + "_bytes"] += count * size
        counts["padded_slots"] += int(((requested < 0) | (requested >= total)).sum())
        data = packs.transpose(2, 3).flatten(3, 4)
        if reuse:
            data = torch.cat((prior.data, data), 1)
    else:
        data = prior.data
    next_bank = None
    if tail:
        if reuse and requested.numel() == 0:
            next_bank = prior
        else:
            # Store no multi-block parent views and no detached prefix references.
            token_ids = ids[:, -1:].clone(memory_format=torch.contiguous_format)
            payload = data[:, -1:].clone(memory_format=torch.contiguous_format)
            next_bank = Bank(token_ids, payload, total)
            counts["bank_bytes"] += b * 3 * size
            counts["bank_id_bytes"] += token_ids.numel() * token_ids.element_size()
    return data, next_bank

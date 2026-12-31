"""Direct CPU SDPA in independent head groups and a tiled full-vocabulary projection."""

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from . import check


class Groups(TorchFunctionMode):
    """Reduce peak memory without changing the sequence extent or the causal mask.

    Restrict this mode to single-request, full causal prefill in a dedicated CPU
    diagnostic. Normal mode dispatch is restored automatically on context exit.
    """

    def __init__(self):
        super().__init__()
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not F.scaled_dot_product_attention:
            return func(*args, **kwargs)
        q, k, v = args
        check(
            q.device.type == "cpu"
            and q.ndim == 4
            and k.shape == v.shape
            and q.size(0) == k.size(0) == 1
            and q.size(1) % k.size(1) == 0
            and q.shape[-2:] == k.shape[-2:]
            and kwargs.get("attn_mask") is None
            and kwargs.get("dropout_p", 0.0) == 0.0
            and kwargs.get("is_causal") is True
            and (q.size(1) == k.size(1) or kwargs.get("enable_gqa")),
            "unsupported SDPA call",
        )
        self.calls += 1
        count = k.size(1)
        return torch.cat(
            [
                func(qa, ka, va, **kwargs)
                for qa, ka, va in zip(
                    q.chunk(count, dim=1),
                    k.split(1, dim=1),
                    v.split(1, dim=1),
                    strict=True,
                )
            ],
            dim=1,
        )


def project(hidden, head, labels, tile=8192):
    """All columns, including the original padded vocabulary, enter every denominator."""
    check(
        head.ndim == hidden.ndim == 2
        and hidden.size(1) == head.size(1)
        and labels.shape == (hidden.size(0),)
        and labels.dtype == torch.long
        and hidden.dtype == head.dtype
        and type(tile) is int
        and tile > 0,
        "invalid output projection",
    )
    logits = hidden.new_empty(len(labels), head.size(0))
    for offset in range(0, len(head), tile):
        weight = head[offset : offset + tile]
        for pos in range(0, len(labels), 32):
            logits[pos : pos + 32, offset : offset + tile] = F.linear(
                hidden[pos : pos + 32], weight
            )
    terms = []
    for rows, truth in zip(logits.split(32), labels.split(32), strict=True):
        check(torch.isfinite(rows).all().item(), "nonfinite output projection")
        terms.append(F.cross_entropy(rows.float(), truth, reduction="none"))
    return torch.cat(terms).double().mean().item()

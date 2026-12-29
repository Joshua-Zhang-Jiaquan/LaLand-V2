"""Synthetic CPU trace of shape-specific K/V gradient initialization."""

from collections import Counter

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class ArchiveTrace(TorchDispatchMode):
    """Record operator output bytes for [B, pages, heads, 16, dim] K/V tables."""

    def __init__(self, heads, dim):
        self.shape = (heads, 16, dim)
        self.bytes = Counter()
        self.calls = Counter()
        self.peak = Counter()
        self.hist = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func._schema.name
        if (
            name in ("aten::index_put", "aten::new_zeros", "aten::zeros", "aten::index_put_")
            and torch.is_tensor(out)
            and out.ndim == 5
            and out.shape[2:] == self.shape
        ):
            size = out.numel() * out.element_size()
            self.bytes[name] += size
            self.calls[name] += 1
            self.peak[name] = max(self.peak[name], size)
            self.hist[(name, out.shape[1])] += 1
        return out

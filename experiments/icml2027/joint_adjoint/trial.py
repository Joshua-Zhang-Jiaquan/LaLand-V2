"""Isolated CPU wiring. Importing this module does not change any model methods."""

from collections import Counter
from contextlib import contextmanager
from typing import NamedTuple
from unittest.mock import patch

import torch

from architecture import memory, network
from architecture.archive import Pages
from long_audit.sparse_trial import GroupedPages


def factor_view(x):
    """Pack each FP64 [2*d_h,1] page payload as [16,d_h/8] with shared storage."""
    if (
        x.dtype != torch.float64
        or x.ndim != 5
        or x.shape[-1] != 1
        or x.shape[-2] % 16
        or not x.shape[-2]
        or x.device.type != "cpu"
    ):
        raise ValueError(
            "expected CPU FP64 gate history [B,pages,H,2*d_h,1] with d_h divisible by 8"
        )
    return x.view(*x.shape[:3], 16, x.shape[-2] // 16)


def unpack(x):
    return x.view(*x.shape[:-2], x.shape[-1] * 16, 1)


class Factors(NamedTuple):
    """No extra channel or token. GroupedPages splits and merges on the page axis."""

    packed: GroupedPages

    @property
    def start(self):
        return self.packed.start

    @property
    def chunks(self):
        return tuple(unpack(c) for c in self.packed.chunks)

    size = Pages.size

    def fetch(self, ids):
        return unpack(self.packed.fetch(ids))

    @staticmethod
    def append(past, x):
        if isinstance(past, Pages):
            past = Pages(tuple(factor_view(c) for c in past.chunks), past.start)
        elif past is not None:
            past = past.packed
        return Factors(GroupedPages.append(past, factor_view(x)))


def kv_payload(x):
    return x.ndim == 5 and x.shape[3] == 16 and x.dtype in (torch.float32, torch.bfloat16)


class Trial:
    """Delegate token IDs, routing and other model paths to the native archive."""

    def __init__(self, policy):
        if policy not in ("native", "kv", "joint"):
            raise ValueError("unknown archive policy")
        self.policy = policy
        self.seen = Counter()

    def append(self, past, x):
        if x.device.type != "cpu":
            raise ValueError("the qualification supports CPU only")
        if kv_payload(x):
            kind = "kv"
            cls = Pages if self.policy == "native" else GroupedPages
        elif x.ndim == 5 and x.dtype == torch.float64:
            kind = "history"
            cls = Factors if self.policy == "joint" else Pages
        elif x.ndim < 5:
            kind = "other"
            cls = Pages
        else:
            raise ValueError("unrecognized train-time page payload")
        self.seen[kind, cls.__name__] += 1
        return cls.append(past, x)


class _Archive:
    def __init__(self, trial):
        self.archive = network.archive
        self.Pages = trial

    def __getattr__(self, name):
        return getattr(self.archive, name)


@contextmanager
def replay(policy):
    """Single-thread, training from an empty prefix. Cover forward and all replay."""

    trial = Trial(policy)
    if policy == "native":
        yield trial
        return
    # Replace two module-local lookups in the disposable process. Keep the
    # original Pages and every callable used by GroupedPages intact.
    with patch.object(network, "archive", _Archive(trial)), patch.object(memory, "Pages", trial):
        yield trial

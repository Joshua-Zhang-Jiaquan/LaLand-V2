"""A small shape-only observer for retained D updates. Never retains input or output tensors."""

from functools import lru_cache

from data import check
from torch.utils._python_dispatch import TorchDispatchMode
from training import execution
from training.attention import fused_work

VERSION = "issued-matrix-v1"
WORLD = 8


@lru_cache(maxsize=2048)
def _kind(func):
    name = func._schema.name.split("::")[-1].removesuffix("_")
    if name in execution.MATRIX:
        return name, False
    if "attention" in name:
        return name, True
    return None


class Meter(TorchDispatchMode):
    """Count logical matrix work in native ATen calls, including checkpoint recomputation."""

    def __init__(self):
        super().__init__()
        self.total = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        out = func(*args, **kw)
        key = _kind(func)
        if key is None:
            return out
        name, fused = key
        if fused:
            result = fused_work(func, name, args, kw)
            check(result is not None, "unaccounted attention backend")
            self.total += result[0][0]
        else:
            self.total += execution.count_op(name, args, kw, out)[0]
        return out


def valid(value):
    return type(value) is int and value > 0


def combine(parts, replay):
    """Keep the two passes separate. No mean substitution across devices or steps."""
    check(type(parts) is list and len(parts) == WORLD and type(replay) is bool, "eight ranks")
    retained, sampled = [], []
    for i, (rank, work, duplicate) in enumerate(parts):
        check(type(rank) is int and rank == i and valid(work), "invalid rank or count")
        check(valid(duplicate) if replay else duplicate is None, "wrong replay increment")
        retained.append(work)
        if replay:
            sampled.append(duplicate)
    return dict(version=VERSION, retained=retained, sampled=sampled)

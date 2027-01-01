"""Sparse, exact first gradient step for generated page pairs. No model imports."""

from collections import Counter
from dataclasses import dataclass

V = 96
MODES = ("pair", "add", "pair_shared", "add_shared", "shift")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_prefix(prefix):
    need(type(prefix) is bytes and 32 <= len(prefix) <= 524256 and len(prefix) % 32 == 0
         and max(prefix) < V, "expected complete visible blocks of generated token IDs")


def read(prefix, addresses, validity, *, enabled):
    """Read the two historical pages, never the recent query or speculative input."""
    check_prefix(prefix)
    end = len(prefix) // 16 - 1
    need(type(enabled) is bool and type(addresses) is tuple and len(addresses) == 2
         and all(type(p) is int and -1 <= p < end for p in addresses)
         and (addresses[0] < 0 or addresses[0] != addresses[1]), "illegal history")
    need(type(validity) is tuple and len(validity) == 32 and all(type(v) is bool for v in validity)
         and validity == tuple(p >= 0 for p in addresses for _ in range(16))
         and (enabled or addresses == (-1, -1)), "inconsistent sparse enable or validity")
    return tuple(prefix[p*16:p*16+16] if p >= 0 else None for p in addresses)


def features(mode, pages):
    """Repeated keys count with multiplicity. Additive weights are halved in Head."""
    need(mode in MODES and type(pages) is tuple and len(pages) == 2 and all(
        p is None or (type(p) is bytes and len(p) == 16 and max(p) < V) for p in pages
    ), "invalid page features")
    slots = (0,) * 16 if mode.endswith("_shared") else range(16)
    if mode.startswith("add"):
        return tuple((j, t) for p in pages if p is not None for j, t in zip(slots, p))
    a, b = pages
    if a is None or b is None:
        return ()
    if mode == "shift":
        b = b[1:] + b[:1]
    return tuple((j, min(x, y), max(x, y)) for j, x, y in zip(slots, a, b))


@dataclass(frozen=True)
class Head:
    mode: str
    counts: dict
    size: int

    def __call__(self, pages):
        # Each observed coordinate contributes count(label) - count(total)/V.
        # Additive coordinates are divided by two at fitting AND prediction.
        totals = Counter()
        for feature in features(self.mode, pages):
            totals.update(self.counts.get(feature, {}))
        mass = sum(totals.values())
        scale = self.size * V * (4 if self.mode.startswith("add") else 1)
        return tuple(4 * (V * totals[y] - mass) / scale for y in range(V))


def fit(mode, examples):
    """One full-batch step at zero, step size four. Each example is (pages, label)."""
    counts = {}
    size = 0
    for pages, y in examples:
        need(type(y) is int and 0 <= y < V, "invalid training token")
        for feature in features(mode, pages):
            counts.setdefault(feature, Counter())[y] += 1
        size += 1
    need(size > 0, "missing training examples")
    return Head(mode, counts, size)

"""One committed counter. The query and retrieved positions never contribute to C."""

from dataclasses import dataclass

import numpy as np


VOCAB = 248070
LIMIT = 524288
PAGE = 16
BLOCK = 32


def need(ok, message):
    if not ok:
        raise ValueError(message)


def tokens(x, *, sentinels=False):
    need(
        type(x) is np.ndarray
        and x.dtype.kind in ("u", "i")
        and ((x >= (-1 if sentinels else 0)) & (x < VOCAB)).all(),
        "invalid token IDs",
    )


@dataclass(frozen=True)
class Features:
    query: np.ndarray
    pages: np.ndarray
    positions: np.ndarray
    counts: np.ndarray
    outside: int

    def item(self):
        return self.query, self.pages, self.positions


class Prefix:
    def __init__(self):
        self.table = np.zeros(VOCAB, dtype=np.uint32)
        self.size = 0

    def append(self, delta):
        tokens(delta)
        need(
            delta.ndim == 1
            and len(delta) > 0
            and len(delta) % BLOCK == 0
            and self.size + len(delta) <= LIMIT,
            "unaligned or excessive history",
        )
        np.add.at(self.table, delta, 1)
        self.size += len(delta)

    def read(self, prefix, item):
        query, pages, positions = item
        tokens(query)
        tokens(pages, sentinels=True)
        need(
            prefix.shape == (self.size,)
            and self.size >= BLOCK
            and query.shape == (PAGE,)
            and pages.shape == (2, PAGE)
            and positions.shape == (2,)
            and positions.dtype.kind == "i"
            and positions[0] != positions[1]
            and positions[0] >= 0
            and np.array_equal(query, prefix[-PAGE:]),
            "wrong query or prefix extent",
        )
        for j, p in enumerate(positions):
            need(
                -1 <= p < self.size // PAGE - 1
                and (
                    (pages[j] == -1).all()
                    if p < 0
                    else np.array_equal(pages[j], prefix[p * PAGE : (p + 1) * PAGE])
                ),
                "wrong raw historical page",
            )
        local = np.concatenate((query, pages[pages >= 0]))
        counts = self.exclude(local, pages)
        return Features(query, pages, positions, counts, self.size - len(local))

    def exclude(self, local, requested):
        tokens(requested, sentinels=True)
        ids = requested.astype(np.int64, copy=False)
        valid = ids >= 0
        used = (ids[..., None] == local).sum(axis=-1)
        counts = self.table[ids.clip(min=0)].astype(np.int64) - used
        need((counts[valid] >= 0).all(), "excluded more than observed")
        return np.where(valid, counts, 0)

    def fallback(self, obs, scored):
        """Read a probability after the input-only features have been finalized."""
        tokens(scored)
        need(scored.shape == (BLOCK,), "wrong scoring width")
        local = np.concatenate((obs.query, obs.pages[obs.pages >= 0]))
        need(self.size == obs.outside + len(local), "cannot rescore stale row")
        count = self.exclude(local, scored)
        return (count.astype(np.float64) + 1 / VOCAB) / (obs.outside + 1)


def outside_reference(prefix, obs, y, b):
    """Independent interval recount on the first and last blocks of sampled rows."""
    from .scalar import outside

    requested = obs.pages.ravel().tolist() + y.tolist()
    fresh, total = outside(prefix.tolist(), obs.positions.tolist(), requested)
    need(
        total == obs.outside
        and fresh[:32] == obs.counts.ravel().tolist()
        and np.array_equal(b, (np.array(fresh[32:]) + 1 / VOCAB) / (total + 1)),
        "independent external count disagreement",
    )

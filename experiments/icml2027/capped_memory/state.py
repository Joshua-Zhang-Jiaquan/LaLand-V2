"""An additive background with a fixed budget for the oldest unpromoted writes.

All boundaries below use page indices, not token offsets. The model and exact
reader still use their original absolute coordinates.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import torch
import model as block
from architecture import memory
from donor_65.members import require
from read_horizon import state as direct

PAGE = 16
SEGMENT = 4096 // PAGE
HISTORY = 3
HORIZON = 16384 // PAGE
MODES = ("baseline", "capped", "recent")


def cutoff(p):
    require(type(p) is int and p >= 0 and p % 2 == 0, "unaligned block boundary")
    return max(0, p // SEGMENT - HISTORY) * SEGMENT


def alpha(mode, start):
    require(
        mode in MODES and type(start) is int and start >= 0 and start % SEGMENT == 0,
        "bad memory rule",
    )
    if not start or mode == "baseline":
        return 1.0
    return min(1.0, HORIZON / start) if mode == "capped" else 0.0


@dataclass(frozen=True)
class Ring:
    """Three complete segment sums and the final sum before the latest page.

    Inputs are individual page writes in chronological order. Do not save any
    per-page stream in the ring. Use query() on the open segment. Only commit
    completed segments, after serving their strictly causal queries.
    """

    totals: tuple = ()
    prior: object = None

    def commit(self, writes):
        require(
            writes.ndim == 5
            and writes.size(1) == SEGMENT
            and writes.dtype == torch.float32,
            "need a full segment of FP32 writes",
        )
        s = memory.advance(torch.zeros_like(writes[:, :1]), writes, None)
        return Ring(
            (*self.totals[-(HISTORY - 1) :], s[:, -1:].clone()), s[:, -2:-1].clone()
        )

    def query(self, writes):
        require(
            writes.ndim == 5
            and 0 < writes.size(1) <= SEGMENT
            and writes.size(1) % 2 == 0
            and writes.dtype == torch.float32,
            "invalid segment",
        )
        prev = None
        if self.totals:
            require(
                1 <= len(self.totals) <= HISTORY
                and all(
                    x.shape == writes[:, :1].shape
                    and x.device == writes.device
                    and x.dtype == torch.float32
                    for x in (*self.totals, self.prior)
                ),
                "wrong ring shape",
            )
            before = sum(self.totals[:-1], torch.zeros_like(self.totals[0]))
            prev = SimpleNamespace(
                full=before + self.totals[-1],
                prior=before + self.prior,
                history=None,
                delay=None,
            )
        return memory.scan(writes, None, None, prev)


def recent(keys, values, pos, start):
    """Offline equivalent. Only the suffix beginning at the first retained segment is encoded here."""
    require(
        pos.ndim == 1
        and pos.numel() > 0
        and pos.dtype == torch.long
        and pos.device.type == "cpu",
        "query positions",
    )
    p = int(pos[0])
    begin = p // SEGMENT * SEGMENT
    require(
        start == cutoff(p)
        and torch.equal(pos, torch.arange(p, p + 2 * len(pos), 2))
        and cutoff(int(pos[-1])) == start,
        "split across segment boundaries",
    )
    b, end, h, d = direct._archive(keys, values, start)
    limit = int(pos[-1]) + 2
    require(
        limit <= end and limit <= begin + SEGMENT and end == limit,
        "unexpected clean suffix",
    )
    span = limit - start
    require(0 < span <= HORIZON, "window bound")
    k, v = (direct._span(z, start)[:, :span] for z in (keys, values))
    ring = Ring()
    for i in range(0, begin - start, SEGMENT):
        ring = ring.commit(block.state_of(k[:, i : i + SEGMENT], v[:, i : i + SEGMENT]))
    page = begin - start
    out = ring.query(block.state_of(k[:, page:], v[:, page:]))
    shift = (p - begin) // 2
    return out._replace(full=out.full[:, shift:], old=out.old[:, shift:])


def blend(global_state, local_state, g, n, a):
    require(
        type(a) is float
        and 0 <= a <= 1
        and global_state.shape == local_state.shape
        and global_state.ndim == 5
        and g.shape == n.shape == global_state.shape[:2]
        and n.dtype == g.dtype == torch.long
        and local_state.dtype == global_state.dtype == torch.float32,
        "bad weighting geometry",
    )
    require(((g >= n) & (n > 0)).all(), "empty or inconsistent background")
    if a == 1.0:
        return global_state
    with block.fp32(global_state):
        scale = (g.float() / (n.float() + a * (g - n).float()))[..., None, None, None]
        out = (a * global_state + (1 - a) * local_state) * scale
    require(
        torch.isfinite(out).all() and (out[..., -1] >= 0).all(),
        "nonfinite state or negative mass",
    )
    direct._count(out[..., -1], g)
    return out


def partition(scan, pos, chosen, keys, values, mode, disable_sparse=False, *, rule):
    require(
        mode == "surviving"
        and disable_sparse is False
        and scan.history is None
        and scan.evicted is None
        and scan.log_at_read is None
        and scan.delay is None,
        "additive corrected sparse only",
    )
    require(
        pos.ndim == 1
        and len(pos) > 0
        and pos.dtype == torch.long
        and pos.device.type == "cpu",
        "invalid page positions",
    )
    require(
        chosen.ndim == 3
        and chosen.shape[1:] == (len(pos), 2)
        and chosen.dtype == torch.long
        and chosen.device.type == "cpu"
        and ((chosen == -1) | ((chosen >= 0) & (chosen < pos[None, :, None] - 1))).all()
        and not ((chosen[:, :, 0] >= 0) & (chosen[:, :, 0] == chosen[:, :, 1])).any(),
        "noncausal or duplicate sparse pages",
    )
    start = cutoff(int(pos[0]))
    require(
        torch.equal(pos, torch.arange(int(pos[0]), int(pos[0]) + 2 * len(pos), 2))
        and int(pos[0]) // SEGMENT == int(pos[-1]) // SEGMENT,
        "one segment per call",
    )
    a = alpha(rule, start)
    full = memory.partition(scan, pos, chosen, keys, values, mode, False)
    if a == 1.0:
        return full
    part = recent(keys, values, pos, start)
    near = direct.partition(part, pos, chosen, keys, values, mode, False, start=start)
    require(
        all(torch.equal(x, y) for x, y in zip(full[1:4], near[1:4], strict=True)),
        "changed exact lane",
    )
    g, n = full[-1], near[-1]
    old = start - ((chosen >= 0) & (chosen < start)).sum(-1)
    require(torch.equal(g - n, old * PAGE), "old coverage mismatch")
    direct._count(full[0][..., -1], g)
    out = blend(full[0], near[0], g, n, a)
    return (out, *full[1:])

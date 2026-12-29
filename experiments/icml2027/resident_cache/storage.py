"""Single-owner CPU append storage. No forward write touches a visible prefix."""

from dataclasses import dataclass

import torch
from architecture import archive


def require(ok, why):
    if not ok:
        raise ValueError(why)


@dataclass(slots=True, eq=False)
class _Buffer:
    data: torch.Tensor
    axis: int
    frontier: int


@dataclass(frozen=True, slots=True, eq=False)
class Span:
    _buffer: _Buffer
    length: int

    def _prefix(self):
        b = self._buffer
        require(0 < self.length <= b.frontier, "invalid visible extent")
        return b.data.narrow(b.axis, 0, self.length)

    def token_read(self, ids):
        require(self._buffer.axis == 1, "expected paged state")
        return archive.Pages((self._prefix(),)).token_read(ids)


def append(past, x, axis, capacity, counts):
    """Capacity and span lengths use tokens for dense, 16-token pages for sparse."""
    require(
        not torch.is_grad_enabled()
        and x.device.type == "cpu"
        and x.dtype in (torch.bfloat16, torch.float32)
        and axis in (1, 2)
        and x.ndim == (5 if axis == 1 else 4)
        and x.size(axis) > 0
        and type(capacity) is int,
        "expected a nonempty inference append",
    )
    n = 0 if past is None else past.length
    end = n + x.size(axis)
    require(end <= capacity, "insufficient capacity")
    shape = list(x.shape)
    shape[axis] = capacity
    old = None if past is None else past._buffer
    if old is not None:
        require(
            old.axis == axis
            and old.data.shape == tuple(shape)
            and old.data.dtype == x.dtype
            and 0 < n <= old.frontier <= capacity,
            "changed cache geometry or precision",
        )
    if old is None or n != old.frontier:
        # New buffers must permit a later no-grad append even if the first call
        # happened inside the stronger inference_mode context.
        with torch.inference_mode(False), torch.no_grad():
            store = x.new_empty(shape)
        b = _Buffer(store, axis, 0)
        counts["allocations"] += 1
        counts["allocated_bytes"] += store.numel() * store.element_size()
        if old is not None:
            visible = past._prefix()
            store.narrow(axis, 0, n).copy_(visible)
            counts["forks"] += 1
            counts["fork_bytes"] += visible.numel() * visible.element_size()
    else:
        b = old
    b.data.narrow(axis, n, x.size(axis)).copy_(x)
    b.frontier = end
    counts["written_bytes"] += x.numel() * x.element_size()
    return Span(b, end)

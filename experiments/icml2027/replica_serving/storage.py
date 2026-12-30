"""One append allocation per K or V history, visible to controls.meter._bytes."""

from dataclasses import dataclass
from typing import NamedTuple

import torch

from architecture.archive import Pages
from resident_cache.storage import require


@dataclass(slots=True)
class _Frontier:
    length: int = 0


class Span(NamedTuple):
    # The native meter traverses tuple fields and deduplicates backing stores.
    data: torch.Tensor
    axis: int
    length: int
    frontier: _Frontier

    def _prefix(self):
        require(0 < self.length <= self.frontier.length <= self.data.size(self.axis), "bad extent")
        return self.data.narrow(self.axis, 0, self.length)

    def token_read(self, ids):
        require(self.axis == 1, "expected a page cache")
        return Pages((self._prefix(),)).token_read(ids)


def validate(past, axis, length, shape, dtype, device):
    if not length:
        require(past is None, "unexpected empty history")
        return
    require(
        type(past) is Span
        and past.axis == axis
        and past.length == past.frontier.length == length
        and 0 < length <= shape[axis]
        and past.data.shape == shape
        and past.data.device == device
        and past.data.dtype == dtype
        and past.data.is_contiguous(),
        "stale or incompatible cache",
    )


def append(past, x, axis, capacity, counts):
    """Append dense tokens along axis 2 or completed 16-token pages along axis 1."""
    require(
        not torch.is_grad_enabled()
        and torch.is_tensor(x)
        and (
            (x.is_cpu and x.dtype in (torch.bfloat16, torch.float32))
            or (x.is_cuda and x.dtype == torch.bfloat16)
        )
        and type(capacity) is int
        and type(axis) is int
        and ((axis == 2 and x.ndim == 4) or (axis == 1 and x.ndim == 5 and x.size(3) == 16))
        and x.numel() > 0
        and (past is None or type(past) is Span),
        "invalid inference append",
    )
    n = 0 if past is None else past.length
    end = n + x.size(axis)
    require(end <= capacity, "insufficient cache capacity")
    shape = (*x.shape[:axis], capacity, *x.shape[axis + 1 :])
    validate(past, axis, n, shape, x.dtype, x.device)
    if past is None:
        # A later no-grad call may extend a history created inside inference_mode.
        with torch.inference_mode(False), torch.no_grad():
            data = x.new_empty(shape)
        frontier = _Frontier()
        counts["allocations"] += 1
        counts["allocated_bytes"] += data.numel() * data.element_size()
    else:
        data, frontier = past.data, past.frontier
    data.narrow(axis, n, x.size(axis)).copy_(x)
    frontier.length = end
    counts["written_bytes"] += x.numel() * x.element_size()
    return Span(data, axis, end, frontier)

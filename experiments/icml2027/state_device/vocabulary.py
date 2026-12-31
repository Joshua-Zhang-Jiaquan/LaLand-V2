"""Keep a fresh FP32 gradient for each nonempty projection on the chosen device."""

from types import SimpleNamespace

import torch

from confirmation_training.binding import bind
from projection_grad import candidate as projection
import state_empty
from stream_cast.candidate import require


def current(device):
    if device.type == "cuda":
        require(
            torch.cuda.is_initialized()
            and torch.cuda.current_device() == device.index
            and torch.cuda.current_stream(device) == torch.cuda.default_stream(device),
            "initialize and select the requested CUDA device and use its default stream",
        )


class _Table(torch.autograd.Function):
    @staticmethod
    def forward(ctx, full, payload, witness):
        require(
            full.device == payload.device
            and full.device.type in ("cpu", "cuda")
            and full.ndim == payload.ndim == 2
            and full.dtype == torch.float32
            and full.requires_grad
            and payload.dtype == torch.bfloat16
            and not payload.requires_grad
            and full.is_contiguous()
            and payload.is_contiguous()
            and 0 < payload.size(0) < full.size(0)
            and 0 < payload.size(1) == full.size(1),
            "expected one FP32 table with a same-device BF16 prefix",
        )
        ctx.device, ctx.shape, ctx.active = full.device, full.shape, payload.shape
        ctx.witness = witness
        return payload

    @staticmethod
    def backward(ctx, grad):
        require(grad.device == ctx.device and grad.shape == ctx.active, "wrong table derivative")
        current(ctx.device)
        return projection._CastAndPad.backward(ctx, grad)


_active = bind(projection._Head._ce, _CastAndPad=_Table)
_dispatch = bind(
    state_empty._ce, state_direct=SimpleNamespace(_ce=_active), _empty=state_empty._head
)


def ce(self, h, y, cache=None):
    d = self._candidate.device
    current(d)
    c = self.cfg
    require(
        self._in_row
        and h.device == y.device == self.table.weight.device == d
        and h.ndim == 2
        and h.shape[1] == c.d_model + 2 * c.page_size
        and h.shape[0] <= c.ce_chunk == 256,
        "expected aligned CE features on the selected device",
    )
    # Only the vocabulary branch drops the two pages of copy adjustments.
    return _dispatch(self, h[..., : c.d_model], y, cache)

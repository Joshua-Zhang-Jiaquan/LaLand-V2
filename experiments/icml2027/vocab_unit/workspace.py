"""First-order, exclusive, single-stream CE for generated valid targets."""

from contextlib import contextmanager

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from state_device import vocabulary
from stream_cast.candidate import identity
from .validate import require


def distinct(*tensors):
    live = [x.untyped_storage().data_ptr() for x in tensors if x.numel()]
    require(len(live) == len(set(live)), "unexpected storage alias")


class Scratch:
    """The staging and sparse derivative buffers are never saved or returned."""

    def __init__(self, device, vocab):
        self.stage = torch.empty((256, vocab), dtype=torch.float32, device=device)
        self.sparse = torch.zeros_like(self.stage)
        self.busy = False
        self.calls = [0, 0]
        self._stamp = self._identity()

    def _identity(self):
        return identity(self.stage), identity(self.sparse)

    @contextmanager
    def enter(self, n, backward):
        vocabulary.current(self.stage.device)
        require(
            0 < n <= 256 and not self.busy and self._stamp == self._identity(),
            "stale or overlapping CE workspace",
        )
        self.busy = True
        self.calls[int(backward)] += 1
        try:
            with torch.autocast(self.stage.device.type, enabled=False):
                yield self.stage[:n], self.sparse[:n]
        except BaseException:
            self._stamp = None
            raise
        else:
            self._stamp = self._identity()
        finally:
            self.busy = False

    def finish(self, forward, backward):
        require(
            not self.busy and self._stamp == self._identity() and self.calls == [forward, backward]
            and not self.sparse.view(torch.int32).count_nonzero().item(),
            "stale derivative or incomplete CE execution",
        )
        self._stamp = None


class _Loss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, y, room):
        n, v = logits.shape
        require(
            logits.is_contiguous() and logits.dtype == torch.bfloat16
            and y.shape == (n,) and y.dtype == torch.long and y.is_contiguous()
            and logits.device == y.device == room.stage.device and v == room.stage.size(1),
            "expected a dense BF16 logit tile and generated targets",
        )
        with room.enter(n, False) as (stage, sparse):
            stage.copy_(logits)
            logp = F.log_softmax(stage, dim=1)
            loss = F.nll_loss(logp, y, reduction="none")
            distinct(stage, sparse, logits, y, logp, loss)
        ctx.room = room
        ctx.save_for_backward(logp, y)
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        # Accessing saved tensors may replay the entire segment. Acquire the
        # workspace only after checkpoint reconstruction has finished.
        logp, y = ctx.saved_tensors
        require(dy.dtype == torch.float32 and dy.shape == y.shape, "wrong CE cotangent")
        with ctx.room.enter(len(y), True) as (stage, sparse):
            where = y[:, None]
            sparse.scatter_(1, where, (-dy)[:, None])
            out = torch.ops.aten._log_softmax_backward_data.out(
                sparse, logp, 1, torch.float32, out=stage
            )
            require(out.data_ptr() == stage.data_ptr(), "unexpected native VJP output")
            sparse.scatter_(1, where, 0.0)
            dx = out.bfloat16()
            distinct(stage, sparse, logp, y, dy, dx)
        return dx, None, None


def tile(head, h, y, room):
    if room is None or not len(y):
        return vocabulary.ce(head, h, y)
    # Mirror state_device.vocabulary.ce and projection_grad.candidate._Head.
    # Keep the sliced FP32 input stride, both linear calls and one fresh
    # BF16 derivative edge per tile, including the original replay path.
    h = h[..., : head.cfg.d_model]
    _, payload = head._lease.projection(head, h)
    source = head.table.weight.view_as(head.table.weight)
    reduced = F.linear(h, head.projection.weight.T)
    table = vocabulary._Table.apply(source, payload, head.witness)
    return _Loss.apply(F.linear(reduced, table), y, room)

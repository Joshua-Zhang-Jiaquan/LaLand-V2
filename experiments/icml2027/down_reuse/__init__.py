"""Opt-in tiny CPU prototype of retained BF16 decoder down products."""

from contextlib import contextmanager
from threading import get_ident

import torch

from confirmation_training.binding import bind
from decoder_refresh import Engine as _Refresh, _Cast, _Projection
from decoder_replay import _Mirror
from stream_cast.candidate import require
from stream_cast.replay import exact

__all__ = ["Engine"]


class _Linear(torch.autograd.Function):
    """Replay a known bias-free BF16 linear value with the original two derivatives."""

    @staticmethod
    def forward(ctx, x, weight, saved):
        require(torch.is_autocast_enabled("cpu") and not torch.is_autocast_cache_enabled()
                and torch.get_autocast_dtype("cpu") == torch.bfloat16
                and all(t.device.type == "cpu" and t.dtype == torch.bfloat16
                        for t in (x, weight, saved))
                and x.requires_grad and weight.requires_grad and not saved.requires_grad
                and x.shape == (1, 2, 32, 64) and weight.shape == (32, 64)
                and saved.shape == (1, 2, 32, 32), "expected a tiny BF16 down product")
        ctx.save_for_backward(x, weight)
        return saved

    @staticmethod
    def backward(ctx, dy):
        require(not torch.is_grad_enabled() and dy.dtype == torch.bfloat16,
                "only a first-order BF16 derivative is supported")
        x, weight = ctx.saved_tensors
        # Match bias-free linear on the flattened row matrix. The master edge
        # outside this Function converts each new BF16 weight VJP to FP32.
        with torch.autocast("cpu", enabled=False):
            g = dy.reshape(-1, weight.shape[0])
            dx = g.mm(weight).view_as(x)
            dw = g.t().mm(x.reshape(-1, weight.shape[1]))
        return dx, dw, None


class _Down(_Projection):
    pending = None

    def forward(self, x):
        require(self.pending is not None, "missing or repeated down projection")
        target, replay = self.pending
        self.pending = None
        require(torch.is_grad_enabled() == replay, "changed projection phase")
        if replay:
            return _Linear.apply(x, _Cast.apply(self.weight, self.payload), target)
        result = super().forward(x)
        require(result.dtype == torch.bfloat16, "unexpected initial projection precision")
        target.copy_(result)
        return result


def _projection(weight):
    return (_Down if weight.shape == (32, 64) else _Projection)(weight)


class _AuditMirror(_Mirror):
    observed = None

    def forward(self, *args):
        values = super().forward(*args)
        # CPU audit only. The normal VJP interface discards its reconstructed outputs.
        self.observed = tuple(t.detach().clone() for t in values)
        return values


_build = bind(_Refresh.__init__, _Projection=_projection, _Mirror=_AuditMirror)


class Engine(_Refresh):
    """One fresh, exclusive CPU D2 mirror, four 64-token cuts per leased row."""

    def __init__(self, net):
        req = getattr(net, "_candidate", None)
        require(req is not None and req.size == "tiny" and req.mode == "cpu_mirror"
                and req.device == torch.device("cpu") and req.width == 256,
                "expected a tiny CPU candidate")
        _build(self, net)
        self._thread = get_ident()
        self._lease = None
        self._failed = False
        self._down = tuple(b.down for b in self._replay.body.body)
        require(len(self._down) == self._n == 4 and all(type(d) is _Down for d in self._down),
                "unexpected tiny decoder")
        self._stage = torch.empty((4, 1, 2, 32, 32), device="cpu", dtype=torch.bfloat16)
        self._slots = torch.empty((4, *self._stage.shape), device="cpu", dtype=torch.bfloat16)
        self._binding = self._storage()
        self._records = {}

    def _storage(self):
        return tuple((id(t), t.data_ptr(), t.shape, t.stride(), t.dtype, t.requires_grad, t._version)
                     for t in (self._slots, self._stage))

    @contextmanager
    def row(self):
        """Return a unique row token. Abort permanently on any incomplete or invalid row."""
        require(not self._failed and self._lease is None and self._thread == get_ident(),
                "overlapping, failed or foreign decoder row")
        try:
            self.check()
            require(self._storage() == self._binding, "changed down storage")
            self._lease = object()
            yield self._lease
            require(not self._failed and not self._records and self._backward == self._n
                    and self._storage() == self._binding, "incomplete or changed decoder row")
            self.check()
        except BaseException:
            self._failed = True
            raise
        finally:
            self._lease = None
            self._records.clear()
            self._replay.body.observed = None
            for d in self._down:
                d.pending = None

    @contextmanager
    def _cut(self, lease, i, replay):
        require(not self._failed and self._lease is not None and get_ident() == self._thread,
                "unavailable row lease")
        self._failed = True
        require(lease is self._lease, "stale row lease")
        require(type(i) is int and 0 <= i < self._n and not torch.is_grad_enabled()
                and not torch.is_inference_mode_enabled() and self._storage() == self._binding
                and (not torch.is_autocast_enabled("cpu") or (
                    torch.get_autocast_dtype("cpu") == torch.bfloat16
                    and not torch.is_autocast_cache_enabled())), "invalid cut or changed storage")
        if replay:
            require(self._initial == self._n and i in self._records, "early or repeated derivative")
            self._stage.copy_(self._slots[i])
        else:
            require(i == self._initial and not self._backward, "out-of-order decoder forward")
        for d, value in zip(self._down, self._stage if replay else self._slots[i], strict=True):
            d.pending = value, replay
        yield
        require(all(d.pending is None for d in self._down), "incomplete down coverage")
        self._replay.body.observed = None
        self._binding = self._storage()
        self._failed = False

    def initial(self, lease, i, x, rot, bank):
        """Capture one set of BF16 products in chronological order. Return hidden and mass."""
        with self._cut(lease, i, False):
            values = super().initial(x, rot, bank)
            # Audit the full cut on CPU so a valid ID cannot conceal unrelated inputs.
            inputs = tuple(t.clone() for t in self._replay.static[:-1])
            self._records[i] = inputs, self._replay.body.observed
        return values

    def backward(self, lease, i, x, rot, bank, dy):
        """Consume the identified cut once. Return four input gradients then all masters."""
        with self._cut(lease, i, True):
            inputs, expected = self._records.pop(i)
            actual = (x, *bank[:3], *rot, *bank[3])
            exact(actual, inputs, "different reconstructed cut")
            values = super().backward(x, rot, bank, dy)
            exact(self._replay.body.observed, expected, "different reconstructed hidden or mass")
        return values

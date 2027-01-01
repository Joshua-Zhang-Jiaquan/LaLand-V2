"""Optional D2 decoder replay with one BF16 projection refresh per complete row."""

from weakref import ref

import torch
from torch import nn
from torch.nn import functional as F

from decoder_graph.body import _meta
from decoder_replay import Engine as _Engine, _masters, _Mirror
from decoder_unit.measure import _policy
from decoder_unit.unit import Replay, sample
from row_projection import PROJECTIONS, _layers
from row_projection.traffic import check_model
from state_device import _student
from state_device.vocabulary import current
from stream_cast.candidate import require

__all__ = ["Engine"]


class _Cast(torch.autograd.Function):
    """One gradient edge per VJP, even when consecutive calls use identical values."""

    @staticmethod
    def forward(ctx, master, payload):
        return payload

    @staticmethod
    def backward(ctx, gradient):
        require(not torch.is_grad_enabled() and gradient.dtype == torch.bfloat16,
                "expected a first-order BF16 linear derivative")
        return gradient.float(), None


class _Projection(nn.Module):
    """Private mirror only. The master remains the sole registered parameter."""

    def __init__(self, weight):
        super().__init__()
        self.weight = weight
        self.register_buffer("payload", weight.detach().to(torch.bfloat16), persistent=False)

    def forward(self, x):
        value = _Cast.apply(self.weight, self.payload) if torch.is_grad_enabled() else self.payload
        return F.linear(x, value)


def _projectors(body):
    return tuple(getattr(block, name) for block in body.body for name in PROJECTIONS)


def _storage(body):
    return tuple((id(layer), id(layer.payload), layer.payload.data_ptr(), _meta(layer.payload))
                 for layer in _projectors(body))


class Engine(_Engine):
    """Compatible with replay_row's complete-forward, then complete-backward order.

    Call check() on both sides of each row, before any optimizer write. A
    failed call invalidates the engine. The outer adapter owns row leases,
    segment identities, DDP edges and first-order VJP order within the row.
    """

    def __init__(self, net):
        req = _student(net)
        tiny = req.size == "tiny"
        require(req.arm == "D2" and req.width == (256 if tiny else 131072)
                and not net._in_row and net._lease is None, "expected idle D2 with full segments")
        self._net, self._device = ref(net), req.device
        self._policy = _policy(req.device)
        self._parameters = _masters(net)
        geometry = check_model(net.cfg, tiny)
        self._n = geometry["segments"]
        require(self._n * req.segment == req.width, "unexpected segment geometry")

        # Construct only the new surfaces. Calling the base constructor would
        # first capture the entire control pair and allocate a second graph pool.
        body = _Mirror(net, self._parameters)
        self._sources = tuple(layer.weight for layer in _layers(net, req))
        for block in body.body:
            for name in PROJECTIONS:
                setattr(block, name, _Projection(getattr(block, name).weight))
        self._payloads = tuple(layer.payload for layer in _projectors(body))
        require(len(self._sources) == len(self._payloads) == geometry["masters"]
                and sum(w.numel() for w in self._sources) == geometry["elements"]
                and all(layer.weight.data_ptr() == p.data_ptr() and layer.weight is not p
                        and layer.payload.dtype == torch.bfloat16 and not layer.payload.requires_grad
                        for layer, p in zip(_projectors(body), self._sources, strict=True)),
                "unexpected projection or disconnected mirror")
        owners = {p.untyped_storage().data_ptr() for p in net.parameters()}
        slots = {t.untyped_storage().data_ptr() for t in self._payloads}
        require(len(slots) == len(self._payloads) and slots.isdisjoint(owners),
                "shared BF16 projection storage")
        self._addresses = _storage(body)
        self._replay = Replay(body, sample(body, 0))
        self._rows = self._initial = self._backward = 0
        self._unavailable = False
        self.check()

    def _versions(self):
        return tuple(t._version for t in (*self._parameters, *self._payloads))

    def _enter(self):
        # Open only after successful completion. An exception invalidates the engine.
        require(not self._unavailable, "unavailable decoder engine")
        self._unavailable = True

    def check(self):
        """Validate the completed row or admit changed master values between rows."""
        self._enter()
        super().check()
        require(_storage(self._replay.body) == self._addresses,
                "changed projection payload binding")
        if self._initial or self._backward:
            require(self._initial == self._backward == self._n
                    and self._versions() == self._stamp, "incomplete or changed decoder row")
            self._rows += 1
            self._initial = self._backward = 0
        self._stamp = self._versions()
        self._unavailable = False

    def _visit(self):
        self._enter()
        current(self._device)
        require(not torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
                and self._versions() == self._stamp,
                "expected unchanged decoder values, no grad and versioned tensors")

    def initial(self, x, rot, bank):
        self._visit()
        require(self._initial < self._n and self._backward == 0, "unexpected decoder forward")
        if self._initial == 0:
            # Always refresh both serial rows, including when the optimizer has
            # not yet stepped. Never replace any address recorded by either graph.
            for dest, source in zip(self._payloads, self._sources, strict=True):
                dest.copy_(source)
            self._stamp = self._versions()
        result = super().initial(x, rot, bank)
        self._initial += 1
        self._unavailable = False
        return result

    def backward(self, x, rot, bank, dy):
        self._visit()
        require(self._initial == self._n and self._backward < self._n, "unexpected decoder VJP")
        result = super().backward(x, rot, bank, dy)
        self._backward += 1
        self._unavailable = False
        return result

    def counts(self):
        """Work of complete, checked rows only. Setup, capture and failed rows excluded."""
        cuts = self._rows * self._n
        return dict(rows=self._rows, initial=cuts, backward=cuts,
                    refreshes=self._rows * len(self._payloads))

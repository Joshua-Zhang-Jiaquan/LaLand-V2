"""Two fixed decoder surfaces. The caller owns all graph edges and row lifetimes."""

from collections import Counter
from copy import deepcopy
from itertools import chain
from weakref import ref

import torch
from torch import nn

from decoder_graph.body import Body, _addresses, _meta, shared, vjp
from decoder_unit.measure import _policy
from decoder_unit.unit import Replay, _initial, sample
from state_device import _student
from state_device.vocabulary import current
from stream_cast.candidate import require

__all__ = ["Engine"]


def _masters(net):
    roots = (net.body, net.final)
    require(net.training and all(
        m.training and not (m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
                            or m._backward_pre_hooks or m._buffers or "forward" in vars(m))
        for root in roots for m in root.modules()
    ), "expected the unmodified trainable decoder without module hooks or buffers")
    parameters = tuple(chain(net.body.parameters(), net.final.parameters()))
    owners = Counter(p.untyped_storage().data_ptr()
                     for _, p in net.named_parameters(remove_duplicate=False) if p.numel())
    full = net._candidate.size == "200m"
    require(len(net.body) == (28 if full else 4)
            and len(parameters) == (197 if full else 29)
            and sum(p.numel() for p in parameters) == (134730880 if full else 37280)
            and all(type(p) is nn.Parameter and p.is_leaf and p.requires_grad
                    and p.is_contiguous() and p.dtype == torch.float32
                    and owners[p.untyped_storage().data_ptr()] == 1 for p in parameters),
            "unexpected decoder inventory or shared master storage")
    return parameters


class _Mirror(nn.Module):
    """Copy module structure only. The memo replaces all weights with detached leaves."""

    forward = Body.forward

    def __init__(self, net, parameters):
        super().__init__()
        self.cfg, self.width = net.cfg, net._candidate.segment
        memo = {id(p): nn.Parameter(p.detach()) for p in parameters}
        self.body, self.final = deepcopy((net.body, net.final), memo)


class Engine:
    """Exclusive first-order D2 cut. Check the binding before and after each row."""

    def __init__(self, net):
        req = _student(net)
        require(req.arm == "D2" and req.width == (256 if req.size == "tiny" else 131072)
                and not net._in_row and net._lease is None, "expected idle D2 with full segments")
        self._net, self._device = ref(net), req.device
        self._policy = _policy(req.device)
        self._parameters = _masters(net)
        body = _Mirror(net, self._parameters)
        self._replay = Replay(body, sample(body, 0))
        self.check()

    @property
    def parameters(self):
        """The actual student Parameters, in body then final RMS registration order."""
        return self._parameters

    def check(self):
        """Validate all master and alias addresses outside the segment hot path."""
        net = self._net()
        require(net is not None and _student(net).device == self._device
                and _policy(self._device) == self._policy, "changed decoder binding or precision")
        graph = self._replay
        require(graph.params == _addresses(graph.body), "changed mirror storage")
        for original, p, mirror in zip(self._parameters, _masters(net),
                                       graph.body.parameters(), strict=True):
            require(original is p and p is not mirror and p.data_ptr() == mirror.data_ptr()
                    and _meta(p) == _meta(mirror) and mirror.is_leaf and mirror.grad is None,
                    "replaced master or disconnected decoder mirror")

    def _load(self, x, rot, bank, tail):
        d = self._device
        current(d)
        require(not torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
                and (not torch.is_autocast_enabled(d.type)
                     or torch.get_autocast_dtype(d.type) == torch.bfloat16)
                and type(rot) is tuple and len(rot) == 2
                and type(bank) is tuple and len(bank) == 4 and type(bank[3]) is shared.Layout,
                "expected a no-grad decoder call with a shared causal bank")
        src = (x, *bank[:3], *rot, *bank[3], *tail)
        dst = self._replay.static
        require(all(type(t) is torch.Tensor and t.layout == torch.strided and t.device == d
                    and t.dtype == dst[i].dtype and t.shape == dst[i].shape
                    and (i < 4 or not t.requires_grad) for i, t in enumerate(src)),
                "unexpected decoder shape, precision, device or differentiable auxiliary input")
        for i, value in enumerate(src):
            dst[i].copy_(value)

    def initial(self, x, rot, bank):
        """Return caller-owned detached hidden states and scalar mass."""
        self._load(x, rot, bank, ())
        r = self._replay
        if self._device.type == "cuda":
            r.fwd.replay()
            values = r.first
        else:
            values = _initial(r.body, r.static)
        return tuple(t.clone() for t in values)

    def backward(self, x, rot, bank, dy):
        """Fresh recomputation with explicit dy. Return four input VJPs then all masters."""
        self._load(x, rot, bank, (dy,))
        r = self._replay
        if self._device.type == "cuda":
            r.derivative.replay()
            values = r.second
        else:
            # This private derivative must never register saved tensors with a
            # surrounding non-reentrant checkpoint, or call original parameter hooks.
            with (torch.enable_grad(), torch.autocast("cpu", enabled=False),
                  torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t)):
                values = vjp(r.body, r.static)
        return tuple(t.clone() for t in values[2:])

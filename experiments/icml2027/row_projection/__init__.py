"""One cached value per decoder master, one FP32 derivative per use."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from threading import get_ident

import torch
from torch import nn
from torch.nn import functional as F

import state_device
from state_device.vocabulary import current
from stream_cast.candidate import identity, require

PROJECTIONS = ("qkv", "out", "gate_up", "down")


@dataclass
class Counts:
    masters: int = 0
    elements: int = 0
    casts: int = 0
    forward: int = 0
    replay: int = 0
    backward: int = 0

    @property
    def retained_bytes(self):
        return self.elements * 2


class _Value(torch.autograd.Function):
    """Expose one immutable BF16 value through a fresh gradient edge."""

    @staticmethod
    def forward(ctx, weight, payload, slot):
        ctx.slot = slot
        return payload

    @staticmethod
    def backward(ctx, grad):
        slot = ctx.slot
        slot.check()
        require(
            not torch.is_grad_enabled()
            and grad.dtype == torch.bfloat16
            and grad.device == slot.weight.device
            and grad.shape == slot.weight.shape,
            "expected first-order BF16 weight derivative",
        )
        slot.counts.backward += 1
        slot.gradients += 1
        return grad.to(torch.float32), None, None


class _Slot:
    """Only the private Linear.forward of a single student is rebound."""

    def __init__(self, layer, net, counts):
        self.layer, self.net, self.counts = layer, net, counts
        self.weight = layer.weight
        self.version = identity(self.weight)
        self.thread = get_ident()
        self.lease = net._lease
        self.device = net._candidate.device
        self.active = False
        self.value = None
        self.stamp = None
        self.calls = self.replays = self.gradients = 0
        counts.masters += 1
        counts.elements += self.weight.numel()

    def check(self):
        require(
            self.active
            and self.net._in_row
            and self.net._lease is self.lease
            and self.layer.forward is self
            and self.layer.training
            and self.layer.weight is self.weight
            and self.weight.requires_grad
            and self.layer.bias is None
            and not (
                self.layer._forward_hooks
                or self.layer._forward_pre_hooks
                or self.layer._backward_hooks
                or self.layer._backward_pre_hooks
            )
            and self.version == identity(self.weight)
            and (self.value is None or self.stamp == identity(self.value)),
            "changed or expired projection",
        )
        current(self.device)

    def __call__(self, x):
        self.check()
        d = self.device
        require(
            (
                # Checkpoint replay can execute on a device autograd worker.
                # The original forward remains exclusive to this row's owner.
                (self.lease.ce_backward and self.lease.counts.backward == 0)
                if self.lease.forward_done
                else get_ident() == self.thread
            )
            and self.lease.entered
            and type(x) is torch.Tensor
            and x.device == d
            and x.dtype in (torch.float32, torch.bfloat16)
            and x.shape[-1] == self.layer.in_features
            and torch.is_grad_enabled()
            and torch.is_autocast_enabled(d.type)
            and torch.get_autocast_dtype(d.type) == torch.bfloat16
            and not torch.is_autocast_cache_enabled(),
            "expected a training projection with uncached BF16 autocast",
        )
        if self.value is None:
            require(not self.lease.forward_done, "unseen weight during replay")
            self.value = self.weight.detach().to(torch.bfloat16)
            self.stamp = identity(self.value)
            self.counts.casts += 1
        if self.lease.forward_done:
            self.replays += 1
            self.counts.replay += 1
        else:
            self.calls += 1
            self.counts.forward += 1
        return F.linear(x, _Value.apply(self.weight, self.value, self))

    def clear(self):
        self.active = False
        self.value = None
        # Do not keep the owner or its activations alive through a retained graph.
        self.net = self.lease = self.layer = self.weight = None


def _layers(net, req):
    width = net.cfg.d_model
    require(
        not net.cfg.hierarchy
        and net.cfg.decoder == "ar"
        and len(net.body) == net.cfg.encoder_layers + net.cfg.denoiser_layers
        and len(net.body) == (4 if req.size == "tiny" else 28),
        "expected a flat student",
    )
    # Reject both tied masters and storage shared with slices elsewhere in the student.
    seen = Counter(
        p.untyped_storage().data_ptr()
        for _, p in net.named_parameters(remove_duplicate=False)
        if p.numel()
    )
    layers = []
    for block in net.body:
        h = block.c.kv_heads * block.c.dh
        n = block.c.ffn
        shapes = ((width + 2 * h, width), (width, width), (2 * n, width), (width, n))
        for name, shape in zip(PROJECTIONS, shapes, strict=True):
            layer = getattr(block, name)
            require(
                type(layer) is nn.Linear
                and "forward" not in vars(layer)
                and layer.forward.__func__ is nn.Linear.forward
                and layer.training
                and layer.bias is None
                and type(layer.weight) is nn.Parameter
                and not (
                    layer._forward_hooks
                    or layer._forward_pre_hooks
                    or layer._backward_hooks
                    or layer._backward_pre_hooks
                ),
                "expected untouched bias-free linear projections",
            )
            p = layer.weight
            require(
                p.shape == shape
                and p.is_leaf
                and p.requires_grad
                and p.is_contiguous()
                and p.dtype == torch.float32
                and p.device == req.device
                and seen[p.untyped_storage().data_ptr()] == 1,
                "unexpected, aliased or ineligible projection master",
            )
            layers.append(layer)
    return layers


@contextmanager
def reuse(net):
    """Enter inside state_device.row_scope before a single streamed forward and backward."""
    req = state_device._student(net)
    require(
        net._in_row
        and net.training
        and net._lease is not None
        and not net._lease.entered
        and not torch.is_inference_mode_enabled()
        and torch.is_grad_enabled(),
        "start before the training forward, inside a fresh state_device row",
    )
    counts = Counts()
    slots = [_Slot(m, net, counts) for m in _layers(net, req)]
    cuts = (req.width + req.segment - 1) // req.segment
    try:
        for s in slots:
            s.layer.forward = s
            s.active = True
        yield counts
        for s in slots:
            s.check()
            require(
                s.calls == s.replays == s.gradients == cuts,
                "incomplete causal projections or backward",
            )
        require(counts.casts == counts.masters, "wrong cast count")
    finally:
        for s in slots:
            if s.active and vars(s.layer).get("forward") is s:
                del s.layer.forward
            s.clear()


@contextmanager
def row_scope(net):
    """Drop-in state_device scope. Expose the original counters for existing harnesses."""
    with state_device.row_scope(net) as counts, reuse(net):
        yield counts

"""Isolated streamed operator experiment. The two released models remain unchanged."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from architecture import Model
from controls import Control


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass
class Counts:
    forward: int = 0
    replay: int = 0
    projections: int = 0
    casts: int = 0
    bytes: int = 0
    backward: int = 0


def identity(weight):
    return (
        weight.data_ptr(),
        weight._version,
        weight.shape,
        weight.stride(),
        weight.dtype,
        weight.device,
    )


class _Lease:
    """Never share a differentiable slice. Each call must enter FP32 accumulation separately."""

    def __init__(self, owner):
        master = owner.table.weight
        require(
            master.requires_grad
            and master.is_leaf
            and master.dtype == torch.float32
            and master.device.type in ("cpu", "cuda")
            and master.is_contiguous(),
            "expected a contiguous trainable FP32 master",
        )
        self.master = master
        self.identity = identity(master)
        self.rows = owner.cfg.text_vocab
        self.counts = Counts()
        self.payload = None
        self.entered = False
        self.forward_done = False
        self.ce_hook = None
        self.ce_backward = False

    def check(self, owner):
        require(
            owner.training
            and owner.table.weight is self.master
            and self.master.requires_grad
            and owner.cfg.text_vocab == self.rows
            and identity(self.master) == self.identity,
            "master changed within row",
        )

    def projection(self, owner, h):
        self.check(owner)
        d = self.master.device.type
        require(
            self.entered
            and h.device == self.master.device
            and torch.is_grad_enabled()
            and torch.is_autocast_enabled(d)
            and torch.get_autocast_dtype(d) == torch.bfloat16
            and not torch.is_autocast_cache_enabled(),
            "expected uncached BF16 autocast",
        )
        # Non-reentrant checkpoints can stop inside the forward implementation.
        if self.forward_done:
            self.counts.replay += 1
        else:
            self.counts.forward += 1
        self.counts.projections += int(h.shape[0])
        source = self.master[: self.rows]
        if self.payload is None:
            self.payload = source.detach().to(torch.bfloat16)
            self.counts.casts += 1
            self.counts.bytes = self.payload.numel() * self.payload.element_size()
        return source, self.payload

    def observe_loss(self, grad):
        require(
            self.forward_done and not self.ce_backward and grad.dtype == torch.float32,
            "expected one loss gradient",
        )
        self.ce_backward = True

    def accumulated(self, grad):
        require(
            self.forward_done and self.counts.backward == 0 and grad.dtype == torch.float32,
            "expected one FP32 master gradient",
        )
        self.counts.backward += 1


class _Stream:
    _lease = None

    @contextmanager
    def one_row(self):
        """Wrap one model forward and its entire backward, within the rank's no_sync policy."""
        require(
            self.training and torch.is_grad_enabled() and self._lease is None,
            "need an idle training model",
        )
        lease = _Lease(self)
        token = lease.master.register_hook(lease.accumulated)
        self._lease = lease
        try:
            yield lease.counts
            lease.check(self)
            require(
                lease.forward_done
                and lease.ce_backward
                and lease.counts.backward == 1
                and lease.counts.replay > 0
                and lease.counts.casts == 1,
                "missing streamed forward or backward",
            )
        finally:
            if lease.ce_hook is not None:
                lease.ce_hook.remove()
            token.remove()
            lease.payload = None
            self._lease = None

    def forward(
        self,
        ids,
        mask,
        t,
        weight,
        segment=4096,
        group=16,
        ck=True,
        policy=None,
        evidence=None,
        teacher=None,
        seeds=None,
    ):
        lease = self._lease
        if lease is not None:
            lease.check(self)
            require(
                not lease.entered
                and policy is None
                and ids.ndim == 2
                and len(ids) == 1
                and ck is True,
                "one streamed checkpointed row only",
            )
            lease.entered = True
        z = super().forward(
            ids, mask, t, weight, segment, group, ck, policy, evidence, teacher, seeds
        )
        if lease is not None:
            lease.forward_done = True
            lease.ce_hook = z[0].register_hook(lease.observe_loss)
        return z

    def _ce(self, h, y, cache=None):
        if self._lease is not None:
            require(cache is None, "unexpected packed cache")
            cache = self._lease.projection(self, h)
        return super()._ce(h, y, cache)


class Research(_Stream, Model):
    """Opt-in only, inherited architecture and state dictionary."""


class Conventional(_Stream, Control):
    """Opt-in equivalent for the independent single-pass controls."""

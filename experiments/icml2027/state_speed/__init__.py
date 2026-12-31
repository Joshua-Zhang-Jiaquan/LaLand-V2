"""Opt-in streamed state students. The original forward retains both FP32 reductions."""

from contextlib import contextmanager

import torch

from architecture import network
from confirmation_training.binding import bind
from cycle_three import model as aligned
from state_loop.model import StateReader
from stream_cast.candidate import require
from stream_outer import model as outer
import stream_state
from stream_state import row_scope

__all__ = ["make", "observe", "row_scope"]


class _Dispatch(outer._Dispatch):
    def __call__(self, fn, *args):
        if getattr(fn, "__code__", None) is outer._GROUP:
            return super().__call__(fn, *args)

        # The original cycle-four guard requires teacher=None. State students
        # instead checkpoint the detached target slice as an explicit input.
        lease = self.owner._lease
        require(
            lease is not None
            and lease.entered
            and getattr(fn, "__self__", None) is self.owner
            and getattr(fn, "__func__", None) is self.method
            and len(args) == 11
            and args[6] is True
            and args[7] is args[10] is None,
            "unexpected student segment",
        )
        start, target = args[5], args[8]
        n = min(self.segment, self.width - start)
        require(
            0 <= start < self.width
            and start % self.segment == 0
            and args[0].shape == (1, n)
            and outer._prefix(args[4], start)
            and target.shape == (1, n // 32, 32, self.owner.cfg.d_model)
            and not target.requires_grad
            and target.device == args[0].device,
            "invalid prefix or teacher slice",
        )
        if not lease.forward_done:
            require(start == self.next_segment, "out-of-order segment")
            self.next_segment += n
        if self.trace is not None:
            (self.trace.rebuilt if lease.forward_done else self.trace.registered).append(start)
            fn = self.trace.wrap(fn, False, lease)
        return outer._CHECKPOINT(fn, *args)


class _Groups(aligned.Model):
    _trace = None

    def forward(self, ids, mask, t, weight, segment, group, ck, policy, evidence, teacher, seeds):
        _, mode, size, bypass, cfg = self._study
        require(
            type(self) is _Student
            and type(self.refiner) is StateReader
            and self.cfg == cfg == self.refiner.cfg
            and type(self.copy_head) is aligned.AlignedHead
            and type(self.encoder[0]) is aligned.prior.LocalMixer
            and aligned.Model.forward is outer._FORWARD
            and network.stream_checkpoint is outer._CHECKPOINT,
            "changed state student",
        )
        require(
            self.training
            and torch.is_grad_enabled()
            and self._lease is not None
            and self._lease.entered
            and ck is True
            and policy is evidence is None
            and teacher is not None
            and ids.dtype == t.dtype == torch.long
            and mask.dtype == torch.bool
            and weight.dtype == torch.float32,
            "expected one teacher-supervised AR row inside row_scope",
        )
        width = ids.size(1)
        outer.check(size, width, segment, group, cfg.ce_chunk)
        dispatch = _Dispatch(self, width, segment, group, mode, bypass)
        forward = bind(outer._FORWARD, stream_checkpoint=dispatch)
        result = forward(
            self, ids, mask, t, weight, segment, group, ck, policy, evidence, teacher, seeds
        )
        require(dispatch.next_group == dispatch.next_segment == width, "incomplete student row")
        return result


# Leave _Stream.forward, _Retain._segment, StateReader and the aligned decoder intact.
class _Student(stream_state.CLASSES["both"], _Groups):
    pass


_classes = {"both": _Student}
_build = bind(stream_state.make, CLASSES=_classes)
observe = contextmanager(bind(outer.observe.__wrapped__, _CLASSES=_classes))


def make(arm, size="tiny", *, bypass=True):
    """Choose the direct group body or the matching nested checkpoint control."""
    require(type(bypass) is bool and size in ("tiny", "200m"), "invalid study")
    net = _build(arm, "both", size)
    net._study = (arm, "both", size, bypass, net.cfg)
    return net

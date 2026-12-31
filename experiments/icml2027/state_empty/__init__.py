"""Tiny CPU study of omitting only the table derivative for zero-target CE calls."""

from contextlib import contextmanager
from types import MethodType, SimpleNamespace

import torch
from confirmation_training.binding import bind
import state_direct
import state_speed
from stream_cast.candidate import require

__all__ = ["make", "row_scope"]


def _constant(full, payload, witness):
    # Keep the row cast and both linear calls. The reduced features still
    # require gradients, so their derivative and the inner projection remain.
    require(full.requires_grad and not payload.requires_grad, "invalid table views")
    return payload


# Only the weight edge on a proven empty tile changes. Keep both existing
# heads, including the aligned feature cut and BF16 lease checks.
_head = bind(state_direct._Head._ce, _CastAndPad=SimpleNamespace(apply=_constant))
_empty = bind(state_direct._ce, _Head=SimpleNamespace(_ce=_head))


def _ce(self, h, y, cache=None):
    require(
        h.ndim == 2
        and y.ndim == 1
        and h.size(0) == y.size(0)
        and y.device == h.device
        and y.dtype == torch.long
        and self._lease is not None
        and cache is None,
        "expected matching streamed features and targets",
    )
    # These are the actual tensors selected by network.Model._segment.
    # Never infer emptiness from label values, masks, loss, or row type.
    if y.numel():
        return state_direct._ce(self, h, y, cache)
    self.witness["empty_replay" if self._lease.forward_done else "empty"] += 1
    return _empty(self, h, y, cache)


def make(arm, size="tiny"):
    return _install(state_direct.make(arm, size))


def _install(net):
    require(net._ce.__func__ is state_direct._ce, "expected the direct head")
    net._ce = MethodType(_ce, net)
    return net


@contextmanager
def row_scope(net):
    require(
        net._ce.__func__ is _ce
        and net._ce.__self__ is net
        and net.table.weight.device.type == "cpu",
        "expected an empty-tile CPU student",
    )
    before = net.witness.copy()
    with state_speed.row_scope(net) as counts:
        yield counts
    seen = net.witness - before
    require(
        seen["empty"] == seen["empty_replay"]
        and seen["backward"] + seen["empty"] == counts.forward == counts.replay > 0,
        "missing vocabulary derivative or replay",
    )
